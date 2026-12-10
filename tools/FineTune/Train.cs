using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text.Json;
using SharpMind.Core;
using SharpMind.Core.Quantization;
using SharpMind.Data;
using SharpMind.Data.Batching;
using SharpMind.Data.Pipeline;
using SharpMind.Data.Records;
using SharpMind.GPU;
using SharpMind.Model;
using SharpMind.Model.Config;
using SharpMind.Model.Format;
using SharpMind.Model.Format.Conversion;
using SharpMind.Training;
using SharpMind.Training.LoRA;
using SharpMind.Training.Optimizers;
using SharpMind.Training.Schedulers;

namespace FineTune;

/// <summary>
/// GGUF -> LoRA fine-tune -> merge -> export .gguf. The proven CARD-1348 round-trip
/// (same load path the CUI's TrainRunner uses), with the GPU engine selected the same
/// way GpuTrainBench does it.
/// </summary>
internal static class Train
{
    public static async Task<int> Run(string[] args)
    {
        if (args.Length < 2) { Console.Error.WriteLine("train <model.gguf> <train.jsonl> [--gpu] [--rank 16] [--alpha rank*2] [--epochs 3] [--batch 8] [--seq 512] [--lr 1e-4] [--out out] [--ckpt-interval 200] [--ckpt-epochs] [--resume <ckpt>]"); return 1; }
        string modelPath = args[0], dataPath = args[1];
        bool useGpu = args.Contains("--gpu");
        int rank = Gen.ArgInt(args, "--rank", 16);
        float alpha = Gen.ArgFloat(args, "--alpha", 2f * rank);
        int epochs = Gen.ArgInt(args, "--epochs", 3);
        int batch = Gen.ArgInt(args, "--batch", 8);
        int seq = Gen.ArgInt(args, "--seq", 512);
        float lr = Gen.ArgFloat(args, "--lr", 1e-4f);
        string outDir = Gen.ArgStr(args, "--out") ?? "out";
        int ckptInterval = Gen.ArgInt(args, "--ckpt-interval", 200);
        string? resume = Gen.ArgStr(args, "--resume");
        Directory.CreateDirectory(outDir);

        var sw = Stopwatch.StartNew();
        void Stage(string s) => Console.WriteLine($"[{sw.Elapsed.TotalSeconds,7:F1}s] {s}");

        // ── load GGUF as F32 training transformer (CUI's TrainRunner path) ──
        var fmt = ModelFormatHelpers.GetFormatForExtension(modelPath) ?? throw new InvalidDataException($"File type not supported: {modelPath}");
        var metaHelper = ModelFormatHelpers.GetModelMetaHelperFor((ModelFormat)fmt);
        metaHelper.Load(modelPath, null, out var meta, out var modelConfig, out var tokenizer);
        if (tokenizer is null) throw new InvalidOperationException("Model file has no embedded tokenizer.");
        var sharpConfig = modelConfig.ForModel();
        var qOps = QuantizationFactory.Create(sharpConfig.ToJigSawMapping());
        using var weights = ModelFactory.CreateWeights(modelConfig, sharpConfig, qOps, modelPath, LoadMode.Full, quantizedResident: false);
        weights.InitializeWeights();
        using var model = ModelFactory.CreateTrainingTransformer(weights, sharpConfig);
        Stage($"model: {Path.GetFileName(modelPath)} {modelConfig.HiddenDim}h {modelConfig.NumLayers}L vocab={modelConfig.VocabSize}");

        using var lora = new LoRAModel(model, new LoRAConfig
        {
            Rank = rank,
            Alpha = alpha,
            TargetModules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"],
        }, seed: 42);
        var parameters = lora.LoRAParameters();
        Stage($"LoRA r={rank} alpha={alpha}: {lora.AdapterCount} adapters, {lora.TrainableRatio():P2} trainable");

        // ── dataset: tokenize once for exact step math, then stream repeats ──
        var docs = File.ReadLines(dataPath)
            .Where(l => !string.IsNullOrWhiteSpace(l))
            .Select(l => JsonDocument.Parse(l).RootElement.GetProperty("text").GetString()!)
            .ToList();
        int eos = tokenizer.EosId >= 0 ? tokenizer.EosId : 0;
        int pad = tokenizer.PadId >= 0 ? tokenizer.PadId : eos;
        // Loss only on assistant tokens: SftBatcher turns the mask into -100 labels, which both
        // engines skip. Rows are packed here because SftBatcher takes one example per row.
        var examples = docs.Select(d => Encode(tokenizer, d)).ToList();
        int truncated = examples.Count(e => e.TokenIds.Count > seq);
        var rows = Pack(examples, seq, eos);
        if (rows.Any(r => r.TokenIds.Count == 0 || r.TokenIds.Count > seq)) throw new InvalidOperationException("packing produced an empty or over-long row");
        long totalTokens = rows.Sum(r => (long)r.TokenIds.Count);
        long lossTokens = rows.Sum(r => (long)r.AssistantMask!.Count(m => m));
        int stepsPerEpoch = (int)Math.Ceiling(rows.Count / (double)batch);
        int totalSteps = stepsPerEpoch * epochs;
        // --ckpt-epochs: one checkpoint per epoch boundary, all kept, so each epoch can be scored afterwards.
        bool ckptEpochs = args.Contains("--ckpt-epochs");
        if (ckptEpochs) ckptInterval = stepsPerEpoch;
        Stage($"data: {docs.Count} docs, {totalTokens / 1000.0:F0}k tokens ({lossTokens / 1000.0:F0}k loss-bearing, {truncated} docs truncated at {seq}) in {rows.Count} rows -> {stepsPerEpoch} steps/epoch x {epochs} epochs = {totalSteps} steps");

        var loader = new RecordDataLoader(new RowSource(rows.Count), new SftBatcher(batch, seq, pad),
            r => rows[int.Parse(r.Text)], maxBatches: totalSteps);

        // ── engine + loop ──
        var ops = TrainingOpsFactory.Create(sharpConfig);
        using var optimizer = new AdamW(parameters, ops, lr: lr, weightDecay: 0f);
        int warmup = Math.Min(Math.Max(10, totalSteps / 20), totalSteps); // smoke runs can be < 10 steps
        var scheduler = new CosineWithWarmup(maxLr: lr, minLr: lr / 10f, warmupSteps: warmup, decaySteps: totalSteps);

        ITrainingEngine? engine = null;
        try
        {
            if (useGpu)
            {
                GpuBackpropEngine.ValidateSupported(model, parameters, sharpConfig);
                var device = GpuDevice.Shared;
                Stage($"GPU device: {device.Description}");
                engine = new GpuBackpropEngine(device, model, parameters, sharpConfig, batch, seq);
            }

            var cfg = new TrainConfig
            {
                TotalSteps = totalSteps,
                GradAccumSteps = 1,
                GradClipNorm = 1f,
                LogInterval = 1, // TrainLoop only calls onStep on LogInterval multiples; the callback below does its own filtering
                CheckpointInterval = ckptInterval,
                CheckpointDir = Path.Combine(outDir, "checkpoints"),
                KeepRecent = ckptEpochs ? 0 : 2, // 0 = TrainLoop prunes nothing
                ResumeFrom = resume,
                // A resume against other rows (new corpus, --seq, --batch) restarts the data at the head.
                DataFingerprint = $"{rows.Count}r/{totalTokens}t/{lossTokens}l/seq{seq}/b{batch}",
            };
            var loop = new TrainLoop(model, parameters, loader, optimizer, scheduler, ops, smmConfig: sharpConfig, config: cfg, engine: engine);

            float firstLoss = -1, lastLoss = -1;
            var stepTimes = new List<double>();
            await loop.RunAsync(onStep: r =>
            {
                if (firstLoss < 0) firstLoss = r.Loss;
                lastLoss = r.Loss;
                stepTimes.Add(r.StepTime.TotalSeconds);
                if (r.Step <= 3 || r.Step % 10 == 0 || r.Step == totalSteps)
                {
                    double steady = stepTimes.Count > 2 ? stepTimes.Skip(2).Average() : stepTimes.Average();
                    var eta = TimeSpan.FromSeconds(steady * (totalSteps - r.Step));
                    Console.WriteLine($"  step {r.Step,5}/{totalSteps}  loss {r.Loss:F4}  gn {r.GradNorm:F2}  {r.StepTime.TotalSeconds,6:F2}s  {batch * seq / r.StepTime.TotalSeconds,6:F0} tok/s  eta {eta:hh\\:mm\\:ss}");
                }
            });
            double perStep = stepTimes.Count > 2 ? stepTimes.Skip(2).Average() : stepTimes.Average();
            Stage($"trained: loss {firstLoss:F4} -> {lastLoss:F4}, {perStep:F2}s/step, {batch * seq / perStep:F0} tok/s fwd+bwd");
        }
        finally
        {
            engine?.Dispose();
        }

        // ── merge + export ──
        lora.Merge();
        Stage("LoRA merged into base weights");
        string smmPath = Path.Combine(outDir, "finetuned.smm");
        string ggufPath = Path.Combine(outDir, "finetuned.gguf");
        SmmTrainingExporter.Export(weights, tokenizer, smmPath, chatTemplate: meta.GetChatTemplate(), model: model);
        SmmToGufConverter.Convert(smmPath, ggufPath);
        File.Delete(smmPath);
        Stage($"exported {ggufPath} ({new FileInfo(ggufPath).Length / 1e9:F2} GB)");
        return 0;
    }

    private const string AssistantOpen = "<|im_start|>assistant\n", TurnClose = "<|im_end|>";

    /// <summary>
    /// Tokenizes a ChatML doc segment by segment, the way inference sees it (the prompt up to
    /// and including the assistant header is encoded alone), and marks each answer plus its
    /// closing im_end token as loss-bearing. Throws when the marked tokens do not decode back to
    /// exactly the answers, so a wrong mask stops the run before it costs anything.
    /// </summary>
    internal static TokenizedExample Encode(SharpMind.Tokenization.Tokenizer tokenizer, string doc)
    {
        var ids = new List<int>();
        var mask = new List<bool>();
        var answers = new System.Text.StringBuilder();
        void Add(string text, bool assistant)
        {
            var t = tokenizer.Encode(text, addBos: false, addEos: false);
            ids.AddRange(t);
            mask.AddRange(Enumerable.Repeat(assistant, t.Length));
        }

        int pos = 0;
        while (doc.IndexOf(AssistantOpen, pos, StringComparison.Ordinal) is int open and >= 0)
        {
            int start = open + AssistantOpen.Length;
            int close = doc.IndexOf(TurnClose, start, StringComparison.Ordinal);
            if (close < 0) throw new InvalidDataException($"assistant turn without {TurnClose}: {doc}");
            int end = close + TurnClose.Length;
            Add(doc[pos..start], false);
            Add(doc[start..end], true);
            answers.Append(doc, start, end - start);
            pos = end;
        }
        if (answers.Length == 0) throw new InvalidDataException($"doc has no assistant turn: {doc}");
        Add(doc[pos..], false);

        var marked = ids.Where((_, i) => mask[i]).ToArray();
        string decoded = tokenizer.Decode(marked, skipSpecials: false);
        if (decoded != answers.ToString())
            throw new InvalidDataException($"loss mask does not cover exactly the answers.\n  expected: {answers}\n  marked:   {decoded}");
        return new TokenizedExample(ids, mask);
    }

    /// <summary>First-fit packing: docs go end to end, EOS between them (never loss-bearing), into
    /// rows of at most <paramref name="seq"/> tokens. A doc longer than a row is truncated.</summary>
    internal static List<TokenizedExample> Pack(IEnumerable<TokenizedExample> docs, int seq, int eos)
    {
        // ponytail: first-fit scan over all rows, O(docs x rows); fine for thousands of docs.
        var rows = new List<(List<int> ids, List<bool> mask)>();
        foreach (var d in docs)
        {
            int take = Math.Min(d.TokenIds.Count, seq);
            int r = rows.FindIndex(x => x.ids.Count + 1 + take <= seq);
            if (r < 0) { rows.Add(([], [])); r = rows.Count - 1; }
            var (ids, mask) = rows[r];
            if (ids.Count > 0) { ids.Add(eos); mask.Add(false); }
            ids.AddRange(d.TokenIds.Take(take));
            mask.AddRange(d.AssistantMask!.Take(take));
        }
        return rows.ConvertAll(x => new TokenizedExample(x.ids, x.mask));
    }

    /// <summary>Record i is row i; RecordDataLoader re-reads it once per epoch.</summary>
    private sealed class RowSource(int count) : IRecordSource
    {
        public long? EstimatedCount => count;
        public string Description => $"{count} packed rows";
        public async IAsyncEnumerable<DataRecord> ReadRecordsAsync([EnumeratorCancellation] CancellationToken ct = default)
        {
            for (int i = 0; i < count; i++) { ct.ThrowIfCancellationRequested(); yield return new DataRecord { Text = i.ToString() }; }
            await Task.CompletedTask;
        }
        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }
}
