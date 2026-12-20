# Module 0 · Infrastructure, and where AI's computing power comes from

## What this module gives you

A working loop that every later module reuses: write code in Codespaces, run it on a free Kaggle GPU, save models to Hugging Face, commit results to GitHub. Nothing lives on your laptop, so any browser on any machine picks up exactly where you left off.

The experiment answers the most basic question in AI engineering: why does everyone need GPUs?

## Step 1 · Predict (write these before running anything)

Answer in your own words, even if you are guessing. The point is to find out where your intuition is wrong.

1. At n = 4096, how many times faster will the T4 GPU be than the CPU, in fp32?
2. At n = 256, will the GPU still be faster? Why or why not?
3. On the GPU, will fp16 be faster than fp32? By roughly how much?
4. On the GPU, will bf16 be as fast as fp16?
5. Kaggle gives you two T4 cards. Will this experiment use both?

> Your predictions:
>
> 1.
> 2.
> 3.
> 4.
> 5.

## Step 2 · Change one thing at a time, and measure

Run `matmul_experiment.py` in Codespaces (CPU only) and on Kaggle (CPU and GPU). It varies three things: device, number format and matrix size. Paste the Kaggle table here.

> Your Kaggle results table:

## Step 3 · The concepts that explain what you saw

Read this only after Steps 1 and 2.

**The work grows with the cube of the size.** Multiplying two n×n matrices takes n×n×n multiply-adds, which is 2n³ floating-point operations. Doubling n multiplies the work by 8. That is why going from 2048 to 4096 is so much slower, and why TFLOPS (2n³ ÷ seconds ÷ 10¹²) is the fair way to compare runs of different sizes. Atlas: *Matrix multiplication*.

**A GPU wins by doing thousands of operations at once.** A CPU has a handful of powerful cores; a GPU has thousands of simple ones, exactly the shape of matrix math. NVIDIA rates the T4 at about 8 TFLOPS in fp32. Compare that with what your CPU row measured. Atlas: *The GPU*, *CUDA*.

**Small problems do not benefit.** Every GPU call carries a fixed cost: launching the work and waiting for it to finish. At n = 256 there are only about 34 million operations, so that fixed cost can dominate. As n grows, the useful work per number moved from memory grows too (2n³ operations over 3n² numbers), and the GPU's parallelism finally pays off. This idea, work per byte moved, is called arithmetic intensity, and it explains a lot of later performance tuning.

**Half precision uses special circuits.** The T4 has tensor cores built for fp16 matrix math, rated around 65 TFLOPS, and fp16 also moves half as many bytes as fp32. Atlas: *Tensor cores and mixed precision*.

**bf16 depends on the hardware generation.** The T4 is a Turing-generation card (compute capability 7.5). Native bf16 tensor cores arrived with the next generation, Ampere (compute capability 8.0). So on a T4, expect bf16 to give little or no speedup, or to be slower. Your table is the evidence, and `check_env.py` reports the card's compute capability.

**"T4 x2" is two separate cards.** PyTorch uses only the first card unless code explicitly splits work across both. This experiment uses one. Later modules that need both will say so. Atlas: *Free cloud GPUs*, *Distributed training*.

## Step 4 · Explain it simply

Write one paragraph that explains to a smart non-engineer why AI runs on GPUs, using your own numbers. If you cannot write it, Module 0 is not done yet.

> Your explanation:

## Done when

- [ ] `python -m unittest discover tests` passes in Codespaces
- [ ] `check_env.py` passes in Codespaces and on Kaggle
- [ ] `results/m0_infra/` holds env and matmul results from both Codespaces and Kaggle
- [ ] A private dataset named `ai-lab-m0-smoke` exists on your Hugging Face account
- [ ] Steps 1, 2 and 4 above are filled in and committed
