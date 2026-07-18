# Bundle submission (BottleCap)

Official channel (from upstream README): create a **git bundle** and email it.

```bash
# From a clone that contains the solution commits (this branch or master after merge):
git bundle create firstname-lastname.bundle --all
```

Email **hey@bottlecapai.com** with subject:

```text
<first name>-<last name> <percentage speedup>
```

Suggested speedup string for this package: **+8.3%** (mean vs sealed F1_seal; see `RESULTS.md`).

Attach:

1. The `.bundle` file  
2. Optionally a short note pointing at `RESULTS.md` + https://nocap.think2earn.com  

A prebuilt bundle may also be produced as `bundles/nocap-solution-claim-stack.bundle` in the campaign workspace (not committed to git if large/local-only).
