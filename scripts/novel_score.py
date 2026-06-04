#!/usr/bin/env python3
"""
Novel Satisfaction Scorer — 小说爽度评分编排脚本

读取项目目录中的全部章节，自动切片（ch1-3 黄金开篇 + 后续每 10 章一切片），
输出结构化评分上下文供 LLM 逐切片评估。

用法:
    python3 novel_score.py --dir ~/novels/my-novel
    python3 novel_score.py --dir ~/novels/my-novel --decay 0.3 --output report.json
    python3 novel_score.py --dir ~/novels/my-novel --slice-size 10 --json

输出模式:
    --json:  输出 JSON（供 agent 消费）
    --prompts:  输出 Markdown 格式的评分 prompts（供 agent 直接评估）
    默认: 两者都输出到 stdout
"""

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

# --- Configuration ---
DEFAULT_SLICE_SIZE = 10        # 每切片的章节数（黄金开篇除外）
GOLDEN_OPENING_CHAPTERS = 3    # 黄金开篇固定章节数
DEFAULT_DECAY_LAMBDA = 0.3     # 时间衰减系数
GOLDEN_WEIGHT = 20             # 黄金开篇权重(%)
DYNAMIC_WEIGHT = 80            # 追更体验总权重(%)
SUMMARY_WORD_LIMIT = 100       # 中文摘要字数上限


def discover_chapters(project_dir: str) -> list[dict]:
    """扫描项目目录，找到所有章节文件。

    Returns:
        List of {filename, path, chapter_num} sorted by chapter number.
        文件名格式: ch{NNN}.md（novel-copilot 格式）或 ch{N}.md
    """
    chapters_dir = Path(project_dir) / "chapters"
    if not chapters_dir.exists():
        raise FileNotFoundError(f"未找到 chapters/ 目录: {chapters_dir}")

    chapter_pattern = re.compile(r"^ch(\d+)\.md$", re.IGNORECASE)
    chapters = []

    for f in sorted(chapters_dir.iterdir()):
        m = chapter_pattern.match(f.name)
        if m:
            chapters.append({
                "filename": f.name,
                "path": str(f),
                "chapter_num": int(m.group(1)),
            })

    if not chapters:
        raise FileNotFoundError(f"chapters/ 目录中未找到章节文件（需要 chNNN.md 格式）")

    chapters.sort(key=lambda c: c["chapter_num"])
    return chapters


def read_chapter(chapter: dict) -> str:
    """读取单章内容，去除 HTML 注释标记。"""
    with open(chapter["path"], "r", encoding="utf-8") as f:
        content = f.read()
    # 移除 HTML 注释（如 <!-- 变速: 冲刺章 -->）
    content = re.sub(r"<!--.*?-->", "", content, flags=re.DOTALL)
    return content.strip()


def count_chinese_chars(text: str) -> int:
    """统计中文字符数（CJK Unified Ideographs）。"""
    count = 0
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf":
            count += 1
    return count


def slice_chapters(chapters: list[dict], project_dir: str) -> list[dict]:
    """将章节切分为评分切片。

    Returns:
        List of {
            slice_index: int,      # 0 = golden opening, 1+ = chase slices
            chapter_range: str,    # "ch1-3" or "ch4-13"
            chapters: list[dict],  # 该切片的章节信息
            is_golden: bool,
            total_chinese_chars: int,
        }
    """
    slices = []
    total = len(chapters)

    # 切片 0: 黄金开篇（前3章）
    golden_chs = chapters[:GOLDEN_OPENING_CHAPTERS]
    if len(golden_chs) < GOLDEN_OPENING_CHAPTERS:
        print(f"⚠️ 警告: 总章节数({total})少于黄金开篇需要的{GOLDEN_OPENING_CHAPTERS}章")

    golden_text = ""
    for ch in golden_chs:
        golden_text += read_chapter(ch) + "\n\n"

    slices.append({
        "slice_index": 0,
        "chapter_range": f"ch{golden_chs[0]['chapter_num']}-ch{golden_chs[-1]['chapter_num']}",
        "chapters": golden_chs,
        "is_golden": True,
        "total_chinese_chars": count_chinese_chars(golden_text),
    })

    # 切片 1+: 每 DEFAULT_SLICE_SIZE 章一切片
    remaining = chapters[GOLDEN_OPENING_CHAPTERS:]
    for i in range(0, len(remaining), DEFAULT_SLICE_SIZE):
        batch = remaining[i : i + DEFAULT_SLICE_SIZE]
        slices.append({
            "slice_index": len(slices),
            "chapter_range": f"ch{batch[0]['chapter_num']}-ch{batch[-1]['chapter_num']}",
            "chapters": batch,
            "is_golden": False,
            "total_chinese_chars": sum(
                count_chinese_chars(read_chapter(ch)) for ch in batch
            ),
        })

    return slices


def compute_time_decay_weights(num_chase_slices: int, decay_lambda: float) -> list[float]:
    """计算追更切片的指数衰减权重。

    Args:
        num_chase_slices: 追更切片数量（≥1）
        decay_lambda: 衰减系数

    Returns:
        List of normalized weights (sum = DYNAMIC_WEIGHT), from earliest to latest.
        weight[i] 对应 chase slice i（即总切片中的 slice_index = i+1）
    """
    if num_chase_slices <= 0:
        return []

    # raw_weights[i] = exp(λ × i), i=0 是最早的追更切片
    raw = [math.exp(decay_lambda * i) for i in range(num_chase_slices)]
    total_raw = sum(raw)
    # 标准化为 DYNAMIC_WEIGHT
    weights = [w / total_raw * DYNAMIC_WEIGHT for w in raw]

    return weights


def build_golden_prompt(slice_data: dict) -> str:
    """构建黄金开篇（切片 0）的评分 prompt。"""
    chs = slice_data["chapters"]
    chapters_list = "\n".join(f"- {ch['filename']} ({count_chinese_chars(read_chapter(ch))}字)"
                              for ch in chs)

    prompt = f"""## 切片 0：黄金开篇评分（{slice_data['chapter_range']}）

**章节清单**：
{chapters_list}

**评分维度（100分制，权重为总分 20%）**：

| 维度 | 满分 | 核心问题 |
|------|------|---------|
| 即刻冲突 | 30 | 前500字是否进入冲突/行动？ |
| 角色锚定 | 25 | 5分钟能否建立对主角的基本认知？ |
| 悬念炸弹 | 25 | 第三章结束时，读者是否必须看下一章？ |
| 世界质感 | 20 | 世界是否有独特的"味道"？ |

**一票否决项**：
- 前1000字无冲突 → 即刻冲突直接0分
- 第三章结束无悬念 → 悬念炸弹直接0分
- 主角人设模糊 → 角色锚定直接0分

**章节全文如下**："""

    for ch in chs:
        content = read_chapter(ch)
        prompt += f"\n\n--- {ch['filename']} ---\n{content}"

    prompt += """

---
**请按以下格式输出评分**：

```json
{
  "slice_index": 0,
  "immediate_conflict": {"score": X, "reason": "简要理由"},
  "character_anchor": {"score": X, "reason": "简要理由"},
  "suspense_bomb": {"score": X, "reason": "简要理由"},
  "world_texture": {"score": X, "reason": "简要理由"},
  "total": X,
  "veto_triggered": false,
  "summary": "100字中文剧情摘要"
}
```"""

    return prompt


def build_chase_prompt(slice_data: dict, prev_summary: str, decay_weight: float) -> str:
    """构建追更切片（切片 i ≥ 1）的评分 prompt。"""
    chs = slice_data["chapters"]
    chapters_list = "\n".join(f"- {ch['filename']} ({count_chinese_chars(read_chapter(ch))}字)"
                              for ch in chs)

    prompt = f"""## 切片 {slice_data['slice_index']}：追更体验评分（{slice_data['chapter_range']}）

**时间衰减权重**：{decay_weight:.1f}%（在追更体验80%中的占比）
**章节清单**：
{chapters_list}

### ⬆️ 上一切片摘要（必读）
{prev_summary}

---

### 评分维度（100分制）

| 维度 | 满分 | 核心问题 |
|------|------|---------|
| 钩子与期待感 | 20 | 最后一章有没有留下"必须买下一章"的钩子？ |
| 爽感释放效率 | 30 | 这10章内，有没有完整的"抑扬顿挫"？有没有连续注水？ |
| 战力平稳度 | 20 | 升级速度合理吗？金手指贬值了吗？战力体系崩了吗？ |
| 期待值管理 | 20 | 给读者画了新的"饼"吗？旧饼有没有推进？ |
| 毒点与崩坏 | 10 | 有没有致命毒点？（绿帽/人设崩塌/强行降智/严重虐主） |

**⚠️ 毒点为一票否决项**：致命毒点 → 该维度直接 0 分，切片总分 0 分，整部小说封顶 60 分。

**章节全文如下**："""

    for ch in chs:
        content = read_chapter(ch)
        prompt += f"\n\n--- {ch['filename']} ---\n{content}"

    prompt += """

---
**请按以下格式输出评分**：

```json
{
  "slice_index": N,
  "hook_loop": {"score": X, "reason": "简要理由"},
  "pacing_payoff": {"score": X, "reason": "简要理由"},
  "power_scale": {"score": X, "reason": "简要理由"},
  "expectation_mgmt": {"score": X, "reason": "简要理由"},
  "risk_control": {"score": X, "reason": "简要理由", "fatal_poison": false},
  "total": X,
  "summary": "100字中文剧情摘要（会传给下一轮评分）"
}
```"""

    return prompt


def aggregate_scores(
    golden_score: dict | None,
    chase_scores: list[dict],
    weights: list[float],
) -> dict:
    """汇总最终得分，应用硬性拦截规则。

    Returns:
        {
            total_score, golden_contribution, chase_contribution,
            low_pace_penalty: bool, poison_veto: bool,
            details: str
        }
    """
    result: dict[str, Any] = {
        "total_score": 0,
        "golden_contribution": 0,
        "chase_contribution": 0,
        "low_pace_penalty": False,
        "poison_veto": False,
        "details": "",
    }

    # 黄金开篇贡献
    if golden_score:
        golden_total = golden_score.get("total", 0)
        result["golden_contribution"] = golden_total * GOLDEN_WEIGHT / 100
        result["total_score"] += result["golden_contribution"]

    # 毒点一票否决检查
    fatal_slices = []
    for cs in chase_scores:
        risk = cs.get("risk_control", {})
        if risk.get("fatal_poison", False) or risk.get("score", 10) <= 2:
            fatal_slices.append(cs["slice_index"])

    if fatal_slices:
        result["poison_veto"] = True
        result["details"] += f"☠️ 毒点一票否决触发！涉及切片: {fatal_slices}\n"

    # 追更体验贡献
    chase_contribution = 0
    for i, cs in enumerate(chase_scores):
        weight = weights[i] if i < len(weights) else 0
        # 如果该切片触发致命毒点 → 切片得分 = 0
        if result["poison_veto"] and cs["slice_index"] in fatal_slices:
            slice_total = 0
        else:
            slice_total = cs.get("total", 0)
        chase_contribution += slice_total * weight / 100

    result["chase_contribution"] = chase_contribution
    result["total_score"] += chase_contribution

    # 连续低分惩罚检查
    pacing_scores = [cs.get("pacing_payoff", {}).get("score", 0) for cs in chase_scores]
    max_consecutive = 0
    current_streak = 0
    for ps in pacing_scores:
        if ps < 18:  # 低于 18/30 = 60%
            current_streak += 1
            max_consecutive = max(max_consecutive, current_streak)
        else:
            current_streak = 0

    if max_consecutive >= 3:
        result["low_pace_penalty"] = True
        result["total_score"] *= 0.85
        result["details"] += f"⚠️ 连续低分惩罚！连续{max_consecutive}个切片爽感释放<60分，总分扣除15%\n"

    # 毒点封顶
    if result["poison_veto"]:
        result["total_score"] = min(result["total_score"], 60)
        result["details"] += "🚫 毒点一票否决：总分封顶 60 分\n"

    result["total_score"] = round(result["total_score"], 1)

    return result


def format_report(
    slices: list[dict],
    golden_score: dict | None,
    chase_scores: list[dict],
    weights: list[float],
    aggregate: dict,
    novel_name: str,
    total_chapters: int,
) -> str:
    """生成 Markdown 格式的评分报告。"""
    report = f"""# 📊 《{novel_name}》爽度评分报告

**总章节数**：{total_chapters} 章
**切片数**：{len(slices)} 个（1 黄金开篇 + {len(slices) - 1} 追更切片）

---

## 📈 总分：**{aggregate["total_score"]} / 100**

| 组成部分 | 得分 | 占比 |
|---------|------|------|
| 黄金开篇（ch1-3） | {golden_score['total'] if golden_score else 'N/A'} | {GOLDEN_WEIGHT}% |
| 追更体验（加权后） | {aggregate['chase_contribution']:.1f} | {DYNAMIC_WEIGHT}% |

"""

    # 黄金开篇详情
    if golden_score:
        report += f"""## 🔍 切片详情

### 切片 0：黄金开篇（ch1-3）— {golden_score['total']}分
| 维度 | 得分 |
|------|------|
| 即刻冲突 | {golden_score['immediate_conflict']['score']}/30 |
| 角色锚定 | {golden_score['character_anchor']['score']}/25 |
| 悬念炸弹 | {golden_score['suspense_bomb']['score']}/25 |
| 世界质感 | {golden_score['world_texture']['score']}/20 |

"""

    # 追更切片详情
    for i, cs in enumerate(chase_scores):
        w = weights[i] if i < len(weights) else 0
        sl = slices[i + 1]  # +1 因为 slices[0] 是黄金开篇
        report += f"""### 切片 {cs['slice_index']}（{sl['chapter_range']}）— {cs['total']}分 | 权重 {w:.1f}%
| 维度 | 得分 |
|------|------|
| 钩子与期待感 | {cs['hook_loop']['score']}/20 |
| 爽感释放效率 | {cs['pacing_payoff']['score']}/30 |
| 战力平稳度 | {cs['power_scale']['score']}/20 |
| 期待值管理 | {cs['expectation_mgmt']['score']}/20 |
| 毒点与崩坏 | {cs['risk_control']['score']}/10 |

"""

    # 拦截规则
    report += "## ⚠️ 拦截规则触发情况\n\n"
    report += f"- 连续低分惩罚：{'✅ 已触发' if aggregate['low_pace_penalty'] else '❌ 未触发'}\n"
    report += f"- 毒点一票否决：{'🚫 已触发' if aggregate['poison_veto'] else '✅ 未触发'}\n"

    if aggregate["details"]:
        report += f"\n{aggregate['details']}\n"

    return report


def main():
    parser = argparse.ArgumentParser(
        description="小说爽度评分编排 — 读取章节 → 切片 → 输出评分上下文",
    )
    parser.add_argument("--dir", required=True, help="小说项目目录（含 chapters/）")
    parser.add_argument("--decay", type=float, default=DEFAULT_DECAY_LAMBDA,
                        help=f"时间衰减系数 (默认: {DEFAULT_DECAY_LAMBDA})")
    parser.add_argument("--slice-size", type=int, default=DEFAULT_SLICE_SIZE,
                        help=f"每切片章节数 (默认: {DEFAULT_SLICE_SIZE})")
    parser.add_argument("--output", "-o", help="输出报告文件路径")
    parser.add_argument("--json", action="store_true", help="仅输出 JSON 切片数据")
    parser.add_argument("--prompts", action="store_true", help="仅输出评分 prompts")
    parser.add_argument("--report", action="store_true",
                        help="生成报告模板（不含评分，供 agent 填充）")

    args = parser.parse_args()

    # 读取章节
    chapters = discover_chapters(args.dir)
    total = len(chapters)
    print(f"📚 发现 {total} 章", file=sys.stderr)

    # 切片
    slices = slice_chapters(chapters, args.dir)
    print(f"🔪 切分为 {len(slices)} 个切片", file=sys.stderr)
    for sl in slices:
        marker = "⭐ 黄金开篇" if sl["is_golden"] else "📖 追更"
        print(f"  切片 {sl['slice_index']}: {sl['chapter_range']} ({sl['total_chinese_chars']}字) {marker}", file=sys.stderr)

    # 计算权重
    num_chase = len(slices) - 1
    weights = compute_time_decay_weights(num_chase, args.decay)
    for i, w in enumerate(weights):
        print(f"  切片 {i+1} 权重: {w:.1f}%", file=sys.stderr)

    novel_name = Path(args.dir).name

    # --- 输出模式 ---

    if args.json:
        # 输出结构化 JSON 供 agent 消费
        output = {
            "novel_name": novel_name,
            "total_chapters": total,
            "decay_lambda": args.decay,
            "slice_count": len(slices),
            "golden_chapters": GOLDEN_OPENING_CHAPTERS,
            "chase_slice_size": DEFAULT_SLICE_SIZE,
            "weights": weights,
            "slices": [],
        }
        for sl in slices:
            slice_data = {
                "slice_index": sl["slice_index"],
                "chapter_range": sl["chapter_range"],
                "is_golden": sl["is_golden"],
                "total_chinese_chars": sl["total_chinese_chars"],
                "chapters": [],
            }
            for ch in sl["chapters"]:
                content = read_chapter(ch)
                slice_data["chapters"].append({
                    "filename": ch["filename"],
                    "chapter_num": ch["chapter_num"],
                    "chinese_chars": count_chinese_chars(content),
                    "content": content,
                })
            output["slices"].append(slice_data)

        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(output, f, ensure_ascii=False, indent=2)
            print(f"✅ JSON 已写入 {args.output}", file=sys.stderr)
        else:
            print(json.dumps(output, ensure_ascii=False, indent=2))
        return

    if args.prompts:
        # 输出评分 prompts — 黄金开篇
        golden = slices[0]
        print(build_golden_prompt(golden))
        print("\n\n" + "=" * 80 + "\n\n")

        # 追更切片 — 第一个没有摘要
        prev_summary = "（这是第一个追更切片，无上一切片摘要。请基于前文黄金开篇内容自行判断上下文。）"
        for i, sl in enumerate(slices[1:], start=1):
            w = weights[i - 1]
            print(build_chase_prompt(sl, prev_summary, w))
            print("\n\n" + "=" * 80 + "\n\n")
            # 实际评分时需要 agent 填入 summary 再传给下一轮
            prev_summary = "（待评分后填入）"
        return

    if args.report:
        # 生成报告模板
        report = format_report(
            slices, None, [],
            weights,
            {"total_score": 0, "golden_contribution": 0, "chase_contribution": 0,
             "low_pace_penalty": False, "poison_veto": False, "details": ""},
            novel_name, total,
        )
        report += "\n> ⚠️ 以上为模板，评分待 LLM 填入。请将各切片评分结果整合后替换。\n"
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(report)
            print(f"✅ 报告模板已写入 {args.output}", file=sys.stderr)
        else:
            print(report)
        return

    # 默认：输出完整上下文
    print(f"# 小说评分上下文: 《{novel_name}》", file=sys.stderr)
    print(f"# 切片数: {len(slices)}, 衰减系数: λ={args.decay}", file=sys.stderr)
    print(f"# 使用方式: agent 逐个切片评分 → 汇总 → 应用拦截规则", file=sys.stderr)


if __name__ == "__main__":
    main()
