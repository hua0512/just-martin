# Example Shared Knowledge Pack (`_example` — ignored until renamed)

Copy this directory to e.g. `data/knowledge/packs/my_team/` and mount `"knowledgePacks": ["my_team"]` in `data/persona/masks/group__qq__<group_id>.json`.

## 发布流程
- 生产环境每周二、周四下午 16:00 统一发布，紧急热修需先在群里 @值班同学 确认。
- 回滚命令：`./scripts/rollback.sh --env prod`。
