# FlowHMR 本仓约定

## 提交必须推送

在本仓库产生任何提交后，**必须立即推送到 `origin`**，不留下未推送的本地提交。提交和推送算同一个动作，没推送就等于没做完：

```powershell
git add <改动的文件>
git commit -m "..."
git push origin main
```

收尾前用 `git status -sb` 确认首行只剩 `## main...origin/main`，没有 `[ahead N]`。

- 推送失败（网络、凭证、被拒绝、非快进）不算完成：说明失败原因，保留可推送的状态，恢复后立刻补推。
- 合并上游时同样要推：`git fetch upstream` → `git merge upstream/main` → 解冲突 → 跑回归 → `git commit` → `git push origin main`。
- 远端分工：`upstream` 指上游 `xiaoerofficial021-collab/FlowHMR-Windows`，只读，不推；`origin` 指本仓 `alwayswinder/FlowHMR-Windows`，提交都推这里。
- 不要用 `push --force` 覆盖 `origin/main`，除非用户明确要求。
