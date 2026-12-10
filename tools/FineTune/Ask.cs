using System.Net.Http.Json;
using System.Text;
using System.Text.Json;

namespace FineTune;

/// <summary>
/// Baseline for a fine-tune: asks each question of a stock model behind an OpenAI-compatible server
/// (llama-server), optionally with every fact's canonical answer supplied in the system prompt.
/// With --facts it is the bar a trained model has to beat; without, the floor.
/// Same transcript layout as <see cref="Eval"/>, so both are graded the same way.
/// A server is used instead of the in-process session because the facts prefix (about 15k tokens)
/// is prefilled once and reused from the server's prompt cache for every question.
/// </summary>
internal static class Ask
{
    public static async Task<int> Run(string[] args)
    {
        if (args.Length < 2) { Console.Error.WriteLine("ask <serverUrl> <questions.txt> [--facts <factsDir>] [--out answers.md] [--max-new 200] [--label name]"); return 1; }
        string url = args[0].TrimEnd('/'), questionsPath = args[1];
        string? factsDir = Gen.ArgStr(args, "--facts");
        string outPath = Gen.ArgStr(args, "--out") ?? "answers.md";
        int maxNew = Gen.ArgInt(args, "--max-new", 200);
        string label = Gen.ArgStr(args, "--label") ?? (factsDir is null ? "stock, no facts" : "stock, facts in prompt");

        var questions = File.ReadLines(questionsPath)
            .Select(l => l.Trim())
            .Where(l => l.Length > 0 && !l.StartsWith('#'))
            .ToList();

        string? system = null;
        if (factsDir is not null)
        {
            var notes = Directory.GetFiles(factsDir, "*.json").OrderBy(f => f, StringComparer.Ordinal)
                .SelectMany(f => JsonDocument.Parse(File.ReadAllText(f)).RootElement.GetProperty("facts").EnumerateArray()
                    .Select(x => x.GetProperty("a").GetString()!))
                .ToList();
            if (notes.Count == 0) { Console.Error.WriteLine($"no facts in {factsDir}"); return 1; }
            system = "Answer the user's question from the notes below. Each line is one note.\n\n" + string.Join("\n", notes.Select(n => "- " + n));
            Console.WriteLine($"{notes.Count} notes in the system prompt, {system.Length} chars");
        }

        using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(30) };
        var md = new StringBuilder();
        md.AppendLine($"# {label}");
        md.AppendLine();
        md.AppendLine($"Server: `{url}` — temperature 0, max {maxNew} new tokens, fresh history per question"
            + (system is null ? ", no system prompt of ours (the chat template adds the model's default system turn)." : $", system prompt = one instruction line plus the canonical answer of every fact in `{factsDir}`."));
        md.AppendLine();

        for (int i = 0; i < questions.Count; i++)
        {
            var messages = new List<object>();
            if (system is not null) messages.Add(new { role = "system", content = system });
            messages.Add(new { role = "user", content = questions[i] });
            var resp = await http.PostAsJsonAsync(url + "/v1/chat/completions",
                new { messages, temperature = 0, max_tokens = maxNew, cache_prompt = true });
            string body = await resp.Content.ReadAsStringAsync();
            if (!resp.IsSuccessStatusCode) { Console.Error.WriteLine($"question {i + 1}: HTTP {(int)resp.StatusCode} {body}"); return 1; }
            string answer = JsonDocument.Parse(body).RootElement.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString()!.Trim();
            Console.WriteLine($"[{i + 1}/{questions.Count}] {questions[i]}");
            md.AppendLine($"**Q{i + 1}: {questions[i]}**");
            md.AppendLine();
            md.AppendLine(answer);
            md.AppendLine();
        }

        File.WriteAllText(outPath, md.ToString(), new UTF8Encoding(false));
        Console.WriteLine($"wrote {outPath}");
        return 0;
    }
}
