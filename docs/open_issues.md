# Open Issues

待修正項目（trust_level != validated 的 benchmark）。

---

## TRI3 continuum buckling

**狀態**：待修正

**當前觀察**

  —

**可能原因**

  —

**下一步修正方向**

  —

---

## Contact Block on Rigid

**狀態**：待修正

**當前觀察**

  力平衡殘差較大，penalty 參數敏感

**可能原因**

  penalty 過硬/過軟、active set 更新、gap 符號

**下一步修正方向**

  檢查 external/internal/contact 力平衡拆解，調整 penalty

---


*由 `scripts/generate_open_issues.py` 從 validation_summary.json 產生*