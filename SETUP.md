# Setup: browser only, nothing installed on your laptop

Everything here happens in a web browser, using **personal** accounts only. Codespaces' free hours exist only on personal GitHub accounts, not company organization accounts, and keeping this work in your own accounts is what lets you continue from any laptop. If your company's network blocks Kaggle or Colab, use a personal device or network for those steps.

**The one rule for tokens:** a token lives only in a platform's secret store (Codespaces secrets, Kaggle secrets, Colab's key panel). Never in code, a notebook cell, a chat window or a document. If a token ever ends up anywhere else, revoke it and create a new one. That takes a minute; a leaked token can cost far more.

---

## Part A · Accounts

**1. GitHub.** Sign in to (or create) a personal account at github.com. Turn on two-factor authentication under Settings > Password and authentication.

**2. Hugging Face.** Create a free account at huggingface.co.

**3. Kaggle.** Create a free account at kaggle.com, then go to your profile picture > Settings > Phone verification and verify. Without this, notebooks get no GPU and no internet.

## Part B · Your repository

**4. Create the repo.** On GitHub: New repository, name it `ai-engineering-lab`, set it to Private, and tick **Add a README file**. (Codespaces needs at least one commit to start from.)

**5. Open a codespace.** On the repo page: Code > Codespaces > Create codespace on main. A full VS Code opens in your browser.

**6. Load the scaffold.** Drag `ai-engineering-lab.zip` from your downloads into the codespace's file explorer. Then, in the terminal:

```bash
unzip -oq ai-engineering-lab.zip -d /tmp/scaffold
cp -r /tmp/scaffold/ai-engineering-lab/. .
rm ai-engineering-lab.zip
git add -A
git commit -m "Module 0: lab scaffold"
git push
```

**7. Rebuild the container.** The codespace was created before the scaffold existed, so its setup has not run yet. Press Ctrl+Shift+P (Cmd+Shift+P on a Mac), run **Codespaces: Rebuild Container**, and wait for it to finish installing.

**8. Check it.** In the terminal:

```bash
python -m unittest discover tests
```

All tests should pass. This needs no tokens yet.

## Part C · Tokens, with the least permission that works

**9. Hugging Face token.** huggingface.co/settings/tokens > Create new token > type **Write** > name it `ai-lab`. Copy it once, straight into the secret stores in step 11.

**10. GitHub token.** github.com/settings/tokens?type=beta (Settings > Developer settings > Personal access tokens > Fine-grained tokens) > Generate new token:
- Expiration: 90 days
- Repository access: **Only select repositories** > `ai-engineering-lab`
- Repository permissions: **Contents: Read and write**. Nothing else.

This token can touch exactly one repository, and only its files. Kaggle uses it to push results back.

**11. Store the tokens.**

In **Codespaces**: github.com/settings/codespaces > New secret > name `HF_TOKEN` > paste the Hugging Face token > repository access: `ai-engineering-lab`. Then restart your codespace (Ctrl+Shift+P > Codespaces: Stop Current Codespace, then reopen it) so the secret is injected.

In **Kaggle**, you add secrets per notebook in step 13. The three you will add:

| Name | Value |
|---|---|
| `HF_TOKEN` | your Hugging Face token |
| `GH_TOKEN` | your fine-grained GitHub token |
| `GH_REPO` | `your-github-username/ai-engineering-lab` |

(The names start with `GH_` rather than `GITHUB_` on purpose: Codespaces reserves the `GITHUB_` prefix.)

**12. Check Codespaces.** In the terminal:

```bash
python modules/m0_infra/check_env.py
python modules/m0_infra/matmul_experiment.py
git add results && git commit -m "Module 0: Codespaces results" && git push
```

Before running the experiment, write your predictions in `modules/m0_infra/README.md`.

## Part D · The GPU run on Kaggle

**13. Import the notebook.** On GitHub, open `modules/m0_infra/bootstrap.ipynb` and download it (the download icon). On Kaggle: Create > New Notebook > File > Import Notebook > upload it.

In the notebook's right-hand panel:
- Settings > Accelerator > **GPU T4 x2**. The session restarts.
- Settings > Internet > **On**.
- Add-ons > Secrets > add the three secrets from the table in step 11, and make sure each one is **ticked for this notebook**. This is the step most often missed.

**14. Run All.** The notebook clones your repo, checks the environment, runs the experiment, uploads the results to a private Hugging Face dataset, and commits them to GitHub. If a check fails, it stops and prints the fix.

**15. Confirm.** Your GitHub repo shows a new commit from `ai-lab-notebook` with Kaggle results in `results/m0_infra/`, and huggingface.co shows a private dataset named `ai-lab-m0-smoke`.

## Optional · Colab

The same notebook runs on Colab: File > Upload notebook. Add the same three secrets with the key icon in the left sidebar, switching on notebook access for each. Runtime > Change runtime type > T4 GPU.

---

## Troubleshooting

| What you see | Most likely cause | Fix |
|---|---|---|
| `CUDA: False` on Kaggle | Accelerator still None, or phone not verified | Settings > Accelerator > GPU T4 x2; verify phone in account settings |
| No internet on Kaggle | Phone not verified, or Internet toggle off | Verify phone; Settings > Internet > On |
| `Secret ... not found on kaggle` | Secret added but not ticked for this notebook | Add-ons > Secrets > tick it |
| `HF_TOKEN missing` in Codespaces | Secret created after the codespace started | Stop and reopen the codespace |
| Git push fails with 403 | Token missing Contents write, or wrong repo selected | Regenerate per step 10 |
| Hugging Face upload 401 or 403 | Token type is Read | Create a Write token per step 9 |
| Codespace install is slow or runs out of space | Wrong PyTorch build | Rebuild the container; it installs the small CPU build |
| Notebook cancels after a minute | Weekly GPU quota used up | Check remaining quota in Kaggle settings; it resets weekly |
