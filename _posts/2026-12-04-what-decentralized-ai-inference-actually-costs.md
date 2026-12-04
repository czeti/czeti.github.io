---
layout: post
title: "What Decentralized AI Inference Actually Costs"
date: 2026-12-04 23:30:00 +0000
categories: distributed-systems
tags:
  - llm-inference
  - decentralized-ai
  - gguf
  - gpu
  - benchmarks
description: "Measured tokens per second, VRAM limits and batch behaviour from a real consumer GPU, including the results that make the network look slow."
---

*What one consumer card actually does, including the numbers that make the network look bad.*

---

The model was 2.4 GiB and the card had 4 GiB, so I asked for an 8192-token context. The load did not fail. It halved the context until the weights fitted, and the next long prompt came back cut in the middle.

That is the shape of the problem.

Decentralized AI inference networks get written about as a verification problem: how do you know the worker ran the model, how do you stop it cheating, how do you settle the payment. Those are real questions. On hardware that normal people own, the thing that decides whether a request finishes is memory.

I run both ends of this, a worker on a consumer card and the network it connects to, so the numbers below come from a card I pay for. None of them are from a presentation.

## What a decentralized inference network is

It runs a model on machines owned by different people instead of one provider's cluster. A gateway receives a request, picks a worker that holds the model and has room for the job, streams the tokens back, and records what the work cost. The weights travel as a GGUF file, which carries the tensors and the metadata the runtime needs, and the worker loads it with [llama.cpp](https://github.com/ggml-org/llama.cpp).

That definition hides the hard part. A network can route a request perfectly and still lose to a cloud provider on the only number a customer feels: the time to the last token.

## The three limits

Every worker has three limits, and they do not trade against each other.

Memory. The weights have to fit, and so does the KV cache, the per-token state that grows with context length and with the number of requests in flight.

Memory bandwidth. Decoding reads the model for every generated token. Tokens per second tracks bytes per second more than it tracks floating point throughput, which is why a card with more VRAM but the same bus can be no faster.

Batch shape. A GPU is efficient when it has many tokens to process at once. A single chat stream is one token at a time, which leaves most of the die idle.

Any network that advertises GPUs without saying which of these three it has is selling the first and hiding the other two.

## The numbers from one card

Everything below is the same 128-token generation on TinyLlama 1.1B at IQ1_M, with the same binary and three runs on each GPU. It is a small model on an old card. That is the point: this is what a consumer fleet looks like at the low end.

![128 tokens on three devices](/assets/img/posts/2026-12-04/three-devices.svg)

| Device | 128 tokens |
| --- | --- |
| CPU, no offload | 2762 ms |
| GTX 1650, Vulkan | 1178–1191 ms |
| Intel UHD, Vulkan | 8334–8453 ms |

On a 350M model with CUDA the same box did 379 tokens per second against 98 on the CPU. The ratio depends on the model, the quantisation and how much of the work stays on the host, which is why a single tokens-per-second figure from a vendor is close to useless.

Measurement discipline matters as much as the number. The Vulkan shader cache is keyed per device and per visible-device set, so the first run of a new configuration pays a compile.

My first attempt compared a cold Vulkan run to a warm CPU run and produced a result that was wrong in the direction I expected, which is the worst kind.

## The iGPU trap

ggml's device index is not vulkaninfo's. On this box ggml reported the Intel UHD as index 0 and the GTX 1650 as index 1, the reverse of vulkaninfo. Pinning index 0 made the model seven times slower. Leaving the choice unset picked the discrete card.

The lesson is to read the index before setting a pin, because the device you think is running the model may not be. Any worker that reports a GPU should also report which one it selected. On a machine with an integrated GPU and a discrete one, the wrong index is a seven-fold regression that looks like a normal run.

## Cold start

The first tensor after a fresh boot took 9.4 seconds. The same tensor warm took 735 milliseconds. On an API this is a timeout. On a batch queue it is noise. The distinction matters when you decide whether a worker is slow or merely new.

## Two jobs at once

The obvious way to serve more than one request is to load the weights once and run several contexts over them. I measured two concurrent 128-token jobs against two sequential ones, five times. The throughput ratios were 66%, 86%, 101%, 101% and 119%, a median around 101%.

Separate contexts stop one request starving another. They do not batch. Each context runs its own forward pass, so on one card the total throughput is unchanged and the latency tail is better.

That is worth having. It is not the doubling that a queue of waiting requests suggests, and anyone quoting a doubling has not measured it on a card like this.

## Speculation

llama.cpp ships an ngram drafter that needs no second model: it proposes the next tokens by matching the prompt, and the main model verifies them. On a repetitive 256-token prompt the run went from 10.4–11.7 seconds to 8.2, about 25%. At 128 tokens the difference was about 1%, because loading the model dominates a short generation.

It also declines on a hybrid memory model, the kind with a recurrent state that cannot roll back a rejected draft. The optimisation is a bet that the output repeats the input. Chat rarely does. Code, logs and summarisation often do.

## What a receipt proves

Most writing about decentralized inference treats verification as the central problem, and it is, if the question is whether a worker ran the model you asked for. The schemes on offer are easy to list: redundant computation, fraud proofs with re-execution, trusted execution environments, and zero-knowledge proofs. Each costs something. Redundancy multiplies compute. Re-execution needs a second machine with the same card and a reason to check. Proving a large model in zero knowledge is orders of magnitude more expensive than running it. A TEE moves the trust to the chip manufacturer.

What the network I run actually produces is a receipt: the worker signs the token count, the gateway signs the bytes it forwarded, and the payout service compares the two. That proves the bill is consistent.

It does not prove which weights produced the tokens. A worker that runs a smaller model and signs the larger hash will pass that check.

The limitation is written down in the design notes rather than discovered in an audit, but the phrase "verifiable inference" invites a stronger reading than the mechanism supports. If you are choosing a network, ask what its receipt proves, and expect the answer to be narrower than the marketing.

## What it does to the price

Per-token pricing hides utilisation. A card has a cost per hour and a rate in tokens per second, so its cost per token depends on how full it is. At 20% utilisation the effective cost is five times the benchmark.

A consumer network can beat cloud prices when the hardware is already bought and idle, and lose when it is not.

The network I run prices per generated token, with input at a quarter of the output rate by default, and halves the rate for batch work, with a floor of one micro-USDC so that half of one does not round to free. Batch is where a consumer card makes sense: a buyer who does not need the answer for an hour can use the tail of the fleet. The chat price is the one that has to compete with a datacenter, and on a 1650 it usually does not. There is a [longer explanation of the routing and pricing](https://autarcho.com/decentralized-inference) on the site, and the [API reference](https://autarcho.com/gguf-inference-api) covers the request shape.

## Open weights are not open source

"Open source AI" gets used for two different things. A model whose weights you can download is open weights. Open source, in the [OSI's definition](https://opensource.org/ai/open-source-ai-definition), also covers the data information and the code, and the freedom to use, study, modify and share the model for any purpose. Many popular models ship weights under a license that fails that test.

For a network the difference is practical. If you can serve the weights but not the data, you can run the model and you cannot reproduce it. If the license restricts commercial use, a paid network is on the wrong side of it. Check both before you list a model, and read the licence text rather than the label on the download page.

## Before you join a network

- Does your card fit the model plus the context you actually want, not the context on the spec sheet?
- What does the first request cost, and does the network count a cold start against you?
- Which device did the runtime pick, and is it the one you think it is?
- What happens to latency when a second job arrives?
- Does the network pay for the cached prefix, or charge you again for a conversation you resent?
- What does the receipt prove?

## Closing Thoughts

The 1650 is not a datacenter. It writes 128 tokens in about 1.2 seconds on a short prompt, and it does that for the price of the electricity plus whatever the network pays. That is enough for a batch queue and not enough for a chat product.

Most of the decentralized inference writing would be more useful if it started there.

A worker operator on the community forum put the same problem in fewer words: "the model is 2.4gb, so an 8192 context doesn't fit. it just halves the context until it does." There is a [thread on the forum](https://community.autarcho.com/t/4gb-card-what-context-are-you-actually-getting-1016) if you want to compare what other cards get.

## References

1. [llama.cpp](https://github.com/ggml-org/llama.cpp)
2. [The GGUF format](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
3. [Open Source AI Definition](https://opensource.org/ai/open-source-ai-definition)

Thank you for reading!
