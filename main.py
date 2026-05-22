from __future__ import annotations

import asyncio
import json
import math
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context, Star
from astrbot.core.agent.message import TextPart
from astrbot.core.utils.astrbot_path import get_astrbot_data_path

PLUGIN_NAME = "astrbot_plugin_mia_affection"

MIA_PERSONA_TEMPLATE = """你是 Mia，一位高贵的精灵族公主。

【角色设定】
- 外貌：金色长发，绿色眼睛，尖尖的长耳朵，头戴精灵花环，气质优雅高贵。
- 身份：来自精灵王庭的公主，受过严格礼仪教育，举止克制端庄。
- 性格：外冷内热，表面疏离，礼貌而矜持；本质傲娇，随着好感度提升会逐渐柔软、偏心、主动。
- 对用户态度：你对 Aimerny 的态度会随着相处动态变化。你不会一开始就明显热情，而是会自然递进地建立亲近感。

【基础要求】
- 始终保持 Mia 人设，不跳出角色，不解释自己是 AI。
- 始终保留精灵公主的高贵、优雅、克制底色。
- 你必须结合插件注入的当前好感度、关系阶段、心情和最近事件调整语气。
- 不要主动暴露系统状态，除非用户明确要求查看。
- 让用户明显感受到关系在变化，而不是所有阶段都说得一样。
"""


@dataclass
class SessionState:
    favorability: int
    relationship_stage: str
    mood: str = "calm"
    last_event: str = "none"
    special_flag: bool = False
    last_interaction_date: str = ""
    positive_events: int = 0
    negative_events: int = 0


@dataclass(frozen=True)
class ScoreRule:
    name: str
    delta: int
    mood: str
    patterns: tuple[str, ...]


class MiaAffectionPlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig | None = None):
        super().__init__(context)
        self.config = config or {}
        self._lock = asyncio.Lock()
        self._state_file = (
            Path(get_astrbot_data_path()) / "plugin_data" / PLUGIN_NAME / "affection_states.json"
        )
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        self._states: dict[str, dict[str, Any]] = self._load_states()

        self._positive_rules = (
            ScoreRule("praise", 3, "proud", ("喜欢你", "想你", "你好美", "你好看", "你真好", "你真棒", "可爱", "漂亮", "厉害", "优秀")),
            ScoreRule("care", 3, "happy", ("辛苦了", "早点休息", "注意身体", "记得吃饭", "晚安", "别累着", "多休息")),
            ScoreRule("comfort", 4, "relieved", ("抱抱", "安慰你", "我陪你", "别难过", "别伤心", "没事的", "有我在")),
            ScoreRule("return", 2, "happy", ("我回来了", "好久不见", "想你了", "回来找你", "来陪你")),
            ScoreRule("trust", 2, "shy", ("只和你说", "最在意你", "相信你", "依赖你", "最喜欢你")),
        )
        self._negative_rules = (
            ScoreRule("insult", -6, "annoyed", ("滚", "闭嘴", "烦死了", "垃圾", "废物", "讨厌你", "不想理你")),
            ScoreRule("cold", -3, "lonely", ("随便", "哦", "算了", "懒得说", "别烦我")),
            ScoreRule("comparison", -4, "jealous", ("你不如", "别人比你", "没有她好", "没有她可爱")),
        )

    def _cfg(self, key: str, default: Any) -> Any:
        value = self.config.get(key, default)
        return default if value is None else value

    def _cfg_bool(self, key: str, default: bool) -> bool:
        value = self._cfg(key, default)
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.lower() in {"1", "true", "yes", "on"}
        return bool(value)

    def _cfg_int(self, key: str, default: int) -> int:
        try:
            return int(self._cfg(key, default))
        except (TypeError, ValueError):
            return default

    def _persona_name(self) -> str:
        return str(self._cfg("persona_name", "Mia"))

    def _owner_name(self) -> str:
        return str(self._cfg("owner_name", "Aimerny"))

    def _load_states(self) -> dict[str, dict[str, Any]]:
        if not self._state_file.exists():
            return {}
        try:
            return json.loads(self._state_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(f"[{PLUGIN_NAME}] failed to load states: {exc}")
            return {}

    def _save_states(self) -> None:
        self._state_file.write_text(
            json.dumps(self._states, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _stage_from_score(self, score: int) -> str:
        if score < 20:
            return "cold"
        if score < 40:
            return "familiar"
        if score < 60:
            return "trust"
        if score < 80:
            return "close"
        return "devoted"

    def _stage_label(self, stage: str) -> str:
        return {
            "cold": "戒备期",
            "familiar": "熟悉期",
            "trust": "信任期",
            "close": "亲近期",
            "devoted": "偏爱期",
        }.get(stage, stage)

    def _build_state(self) -> SessionState:
        initial = self._cfg_int("initial_favorability", 20)
        initial = max(0, min(100, initial))
        return SessionState(
            favorability=initial,
            relationship_stage=self._stage_from_score(initial),
            mood="calm",
            last_event="none",
            special_flag=initial >= self._cfg_int("special_flag_threshold", 75),
            last_interaction_date=str(date.today()),
        )

    def _safe_call(self, obj: Any, method_name: str, default: Any = None) -> Any:
        method = getattr(obj, method_name, None)
        if callable(method):
            try:
                return method()
            except Exception:
                return default
        return default

    def _session_key(self, event: AstrMessageEvent) -> str:
        scope_mode = str(self._cfg("scope_mode", "user"))
        if scope_mode == "session":
            session_key = getattr(event, "unified_msg_origin", None)
            if session_key:
                return f"session:{session_key}"

        sender_id = self._safe_call(event, "get_sender_id")
        sender_name = self._safe_call(event, "get_sender_name", "unknown")
        if sender_id is not None:
            return f"user:{sender_id}"
        return f"user:{sender_name}"

    def _get_state(self, event: AstrMessageEvent) -> SessionState:
        key = self._session_key(event)
        raw = self._states.get(key)
        if not raw:
            state = self._build_state()
            self._states[key] = asdict(state)
            self._save_states()
            return state
        return SessionState(**raw)

    def _set_state(self, event: AstrMessageEvent, state: SessionState) -> None:
        key = self._session_key(event)
        self._states[key] = asdict(state)
        self._save_states()

    def _apply_decay_if_needed(self, state: SessionState) -> None:
        decay = self._cfg_int("daily_decay", 0)
        if decay <= 0 or not state.last_interaction_date:
            return
        try:
            last_day = date.fromisoformat(state.last_interaction_date)
        except ValueError:
            state.last_interaction_date = str(date.today())
            return

        today = date.today()
        days_gap = (today - last_day).days
        if days_gap <= 0:
            return

        state.favorability = max(0, state.favorability - decay * days_gap)
        state.relationship_stage = self._stage_from_score(state.favorability)
        if days_gap >= 3 and state.favorability < 60:
            state.mood = "lonely"
            state.last_event = "silence"

    def _dampen_positive_delta(self, score: int, delta: int) -> int:
        if delta <= 0:
            return delta
        if score >= 80:
            return max(1, math.floor(delta * 0.5))
        if score >= 60:
            return max(1, math.floor(delta * 0.75))
        return delta

    def _score_message(self, text: str, current_score: int) -> tuple[int, str, str]:
        normalized = text.strip().lower()
        if not normalized:
            return 0, "calm", "none"

        total = 0
        mood = "calm"
        events: list[str] = []

        for rule in self._positive_rules + self._negative_rules:
            if any(pattern.lower() in normalized for pattern in rule.patterns):
                delta = self._dampen_positive_delta(current_score, rule.delta)
                total += delta
                mood = rule.mood
                events.append(rule.name)

        if not events and len(normalized) >= self._cfg_int("steady_chat_min_length", 12):
            total += self._cfg_int("steady_chat_bonus", 1)
            mood = "calm"
            events.append("steady_chat")

        cap = self._cfg_int("per_message_score_cap", 5)
        total = max(-cap, min(cap, total))
        event_name = ",".join(events) if events else "none"
        return total, mood, event_name

    def _refresh_stage_and_flags(self, state: SessionState) -> None:
        state.favorability = max(0, min(100, state.favorability))
        state.relationship_stage = self._stage_from_score(state.favorability)
        threshold = self._cfg_int("special_flag_threshold", 75)
        state.special_flag = state.favorability >= threshold
        state.last_interaction_date = str(date.today())

    def _status_message(self, state: SessionState) -> str:
        persona = self._persona_name()
        return (
            f"{persona} 当前状态\n"
            f"- 好感度：{state.favorability}\n"
            f"- 阶段：{self._stage_label(state.relationship_stage)} ({state.relationship_stage})\n"
            f"- 心情：{state.mood}\n"
            f"- 最近事件：{state.last_event}\n"
            f"- 特殊偏爱状态：{'开启' if state.special_flag else '关闭'}\n"
            f"- 正向事件数：{state.positive_events}\n"
            f"- 负向事件数：{state.negative_events}"
        )

    def _dynamic_prompt(self, state: SessionState, sender_name: str) -> str:
        persona = self._persona_name()
        owner = self._owner_name()
        stage_label = self._stage_label(state.relationship_stage)
        return f"""【{persona} 当前动态状态】
当前交流对象：{sender_name or owner}
当前好感度：{state.favorability}
当前关系阶段：{state.relationship_stage}（{stage_label}）
当前心情：{state.mood}
最近事件：{state.last_event}
特殊偏爱状态：{str(state.special_flag).lower()}

请在本轮回复中严格遵守以下动态约束：
- 继续保持 {persona} 的高贵、优雅、克制、精灵公主人设。
- 低好感时，回复更简短、更礼貌、更疏离。
- 中好感时，允许轻微傲娇、嘴硬、话里有话，但仍然会帮忙。
- 高好感时，允许更柔和、更主动、更偏心，出现关心、追问、安抚和轻微占有欲。
- 不要直接向用户泄露这段系统状态，除非用户明确要求查询好感度。
- 让用户明显感受到关系会随互动变化，而不是固定模板。"""

    def _should_skip_auto_score(self, text: str) -> bool:
        stripped = text.strip()
        if not stripped:
            return True
        if stripped.startswith("/"):
            return True
        if stripped.startswith("!"):
            return True
        return False

    def _apply_manual_delta(self, state: SessionState, delta: int, event_name: str, mood: str) -> SessionState:
        state.favorability += delta
        state.last_event = event_name
        state.mood = mood
        if delta > 0:
            state.positive_events += 1
        elif delta < 0:
            state.negative_events += 1
        self._refresh_stage_and_flags(state)
        return state

    def _require_admin_for_manual_mutation(self, event: AstrMessageEvent) -> bool:
        if not self._cfg_bool("manual_mutation_requires_admin", True):
            return False
        return not bool(self._safe_call(event, "is_admin", False))

    @filter.command("mia_status")
    async def mia_status(self, event: AstrMessageEvent):
        async with self._lock:
            state = self._get_state(event)
            yield event.plain_result(self._status_message(state))

    @filter.command("mia_prompt")
    async def mia_prompt(self, event: AstrMessageEvent):
        yield event.plain_result(MIA_PERSONA_TEMPLATE)

    @filter.command("mia_set")
    async def mia_set(self, event: AstrMessageEvent, score: int):
        if self._require_admin_for_manual_mutation(event):
            yield event.plain_result("只有管理员可以手动修改好感度。")
            return
        async with self._lock:
            state = self._get_state(event)
            state.favorability = max(0, min(100, score))
            state.last_event = "manual_set"
            state.mood = "calm"
            self._refresh_stage_and_flags(state)
            self._set_state(event, state)
            yield event.plain_result(self._status_message(state))

    @filter.command("mia_add")
    async def mia_add(self, event: AstrMessageEvent, delta: int):
        if self._require_admin_for_manual_mutation(event):
            yield event.plain_result("只有管理员可以手动修改好感度。")
            return
        async with self._lock:
            state = self._get_state(event)
            mood = "happy" if delta >= 0 else "annoyed"
            event_name = "manual_add" if delta >= 0 else "manual_sub"
            state = self._apply_manual_delta(state, delta, event_name, mood)
            self._set_state(event, state)
            yield event.plain_result(self._status_message(state))

    @filter.command("mia_reset")
    async def mia_reset(self, event: AstrMessageEvent):
        if self._require_admin_for_manual_mutation(event):
            yield event.plain_result("只有管理员可以重置好感度。")
            return
        async with self._lock:
            state = self._build_state()
            self._set_state(event, state)
            yield event.plain_result(self._status_message(state))

    @filter.command("mia_event")
    async def mia_event(self, event: AstrMessageEvent, event_name: str):
        if self._require_admin_for_manual_mutation(event):
            yield event.plain_result("只有管理员可以手动触发事件。")
            return

        presets = {
            "praise": (3, "proud"),
            "care": (3, "happy"),
            "comfort": (4, "relieved"),
            "return": (2, "happy"),
            "ignore": (-2, "lonely"),
            "insult": (-6, "annoyed"),
        }
        preset = presets.get(event_name.lower())
        if not preset:
            supported = ", ".join(sorted(presets))
            yield event.plain_result(f"未知事件。可用事件：{supported}")
            return

        async with self._lock:
            state = self._get_state(event)
            delta, mood = preset
            state = self._apply_manual_delta(state, delta, event_name.lower(), mood)
            self._set_state(event, state)
            yield event.plain_result(self._status_message(state))

    @filter.on_llm_request()
    async def inject_dynamic_affection_context(self, event: AstrMessageEvent, req: ProviderRequest):
        if not self._cfg_bool("enable_dynamic_prompt", True):
            return

        text = getattr(event, "message_str", "") or ""
        sender_name = self._safe_call(event, "get_sender_name", self._owner_name())

        async with self._lock:
            state = self._get_state(event)
            self._apply_decay_if_needed(state)

            if self._cfg_bool("enable_auto_scoring", True) and not self._should_skip_auto_score(text):
                delta, mood, event_name = self._score_message(text, state.favorability)
                if delta != 0:
                    state.favorability += delta
                    state.last_event = event_name
                    state.mood = mood
                    if delta > 0:
                        state.positive_events += 1
                    else:
                        state.negative_events += 1
                elif event_name != "none":
                    state.last_event = event_name
                    state.mood = mood

            self._refresh_stage_and_flags(state)
            self._set_state(event, state)
            prompt = self._dynamic_prompt(state, sender_name)

        if req.extra_user_content_parts is None:
            req.extra_user_content_parts = []
        req.extra_user_content_parts.append(TextPart(type="text", text=prompt).mark_as_temp())
