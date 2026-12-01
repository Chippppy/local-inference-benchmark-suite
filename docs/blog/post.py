"""Source of the write-up. Build: python3 ../docs/build_post.py docs/blog/post.py docs/blog/LocalInferenceBenchmark-Post.html"""

TITLE = "What speeds up a local model? Measurements from one RTX 5090"
SUMMARY = "Speculative decoding, concurrency, context length and quantisation on llama.cpp, with accuracy checked."
META = "Nov 2026 · Python · Local LLMs"
REPO = "local-inference-benchmark-suite"
BODY = """
<h2>What this is</h2>
<p>An AI model running on your own computer writes its answer a few letters at a time, and large models are slow. This project tries the settings that are meant to speed that up, one at a time, and checks whether the answers get worse.</p>
<figure class="post-figure">
    <picture>
        <source media="(max-width: 600px)" srcset="../assets/drafting-explainer-phone.svg">
        <img src="../assets/drafting-explainer.svg" alt="A large model writing on its own, compared with a small model guessing ahead and the large model checking" loading="lazy">
    </picture>
    <figcaption>One of the settings tested: speculative decoding.</figcaption>
</figure>

<h2>The question</h2>
<p>Running a language model on your own graphics card means choosing a model, a quantisation, a context size and a handful of server flags. Advice is easy to find and hard to compare. I wanted numbers for my own machine, produced by one command that anyone can rerun, with a check on whether the faster settings give worse answers.</p>

<h2>How it was measured</h2>
<p>A Python runner starts a fresh <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a> server for each of 33 cases, sends a warm-up request, then measures. Token counts and speeds come from the server. Sampling is greedy, prompt caching is off, and speed cases are repeated three times. Memory is the peak sampled from the GPU.</p>
<p>Three models were tested: Muse Glimmer 30B, Qwen 3.8 27B and Inkling 2 Mini, with Qwen quantised three ways from the same source file. Accuracy used 100 questions from GSM8K.</p>

<h2>Speculative decoding</h2>
<p>A small draft model proposes several tokens and the large one checks them at once. It was the largest gain: 2.37× on Muse Glimmer, 2.85× on Qwen and 1.32× on Inkling, for 1.5 to 3.4 GiB more memory. It depends on how predictable the text is. Reasoning prompts gained 1.5× to 3.2×, chat prompts only 1.1× to 2.2×.</p>
<figure class="post-figure">
    <picture>
        <source media="(max-width: 600px)" srcset="../assets/llm-bench-speculative-phone.png">
        <img src="../assets/llm-bench-speculative.png" alt="Bar chart of tokens per second with speculative decoding off and on for three models" loading="lazy">
    </picture>
    <figcaption>One request at a time. Median of three repeats over ten prompts.</figcaption>
</figure>

<h2>Several requests at once</h2>
<p>Four concurrent requests raised total throughput 2.0× to 3.2×, while each request slowed down and waited longer for its first token. Drafting still helped under load, but by less: 1.2× to 1.7×.</p>
<figure class="post-figure">
    <picture>
        <source media="(max-width: 600px)" srcset="../assets/llm-bench-concurrency-phone.png">
        <img src="../assets/llm-bench-concurrency.png" alt="Bar chart of total throughput with four concurrent requests, drafting off and on" loading="lazy">
    </picture>
    <figcaption>Total tokens per second across four simultaneous requests.</figcaption>
</figure>

<h2>Long prompts and quantisation</h2>
<p>The models differed most on long prompts. The first token of a 24,600-token prompt took 7.2 s on Muse Glimmer, 7.6 s on Qwen and 14.2 s on Inkling.</p>
<figure class="post-figure">
    <picture>
        <source media="(max-width: 600px)" srcset="../assets/llm-bench-context-phone.png">
        <img src="../assets/llm-bench-context.png" alt="Line chart of peak GPU memory against context size for three models" loading="lazy">
    </picture>
    <figcaption>Peak GPU memory by context size, with the card's capacity for scale.</figcaption>
</figure>
<p>Moving Qwen from Q6_K to Q4_K_M ran 20% to 21% faster in 4.8 GiB less memory.</p>
<div class="post-table"><table>
    <tr><th>Qwen 3.8 27B</th><th>Tokens/s with drafting</th><th>GSM8K correct</th></tr>
    <tr><td>Q4_K_M</td><td>221.7</td><td>95 / 100</td></tr>
    <tr><td>Q5_K_M</td><td>201.4</td><td>95 / 100</td></tr>
    <tr><td>Q6_K</td><td>184.1</td><td>96 / 100</td></tr>
</table></div>

<h2>Did speed cost accuracy?</h2>
<p>Not in any way this test could detect. All models scored 94 to 96 out of 100, and the intervals overlap. On four questions that most or all models "got wrong", the answer key itself looks ambiguous or mistaken, so the models cannot score much higher on this test. Turning drafting on gave the same verdict on every question, although only 66 answers were word-for-word identical.</p>

<h2>What I learned</h2>
<p>The first version of this benchmark produced tidy tables that were wrong. It counted words and labelled them tokens, so its headline speed was well under what the server itself reported. Nothing crashed and the tests passed. The fix was to take counts from the server, cross-check them against client timings, and write a test that recalculates every published figure from the raw data.</p>
<p>On these numbers the practical default is drafting on and Q4_K_M, with the caveat that grade-school arithmetic is too easy a test to rule out a quality cost elsewhere.</p>
<p><em>Disclosure:</em> this project was written with AI coding agents. The first version came from one set of agents; an audit with another found the problem above and led to the rebuild.</p>

<h2>What's next</h2>
<p>A harder accuracy set, more varied prompts, repeated sessions to see how much results drift between days, and controlled power and temperature. These numbers describe one card and should not be read as a ranking of the models.</p>
"""
