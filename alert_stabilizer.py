"""Confirmação temporal independente por classe e regra."""
from threading import RLock
from time import monotonic

class AlertStabilizer:
    def __init__(self, confirm=5, clear=10, max_gap=5.0):
        if not 5 <= confirm <= 10 or not 5 <= clear <= 10:
            raise ValueError("Use 5 a 10 quadros.")
        self.confirm, self.clear, self.max_gap = confirm, clear, max_gap
        self.states = {}
        self.lock = RLock()

    def reset(self):
        with self.lock:
            self.states.clear()

    def update(self, evaluation, source="local", context=None, now=None):
        now = monotonic() if now is None else now
        with self.lock:
            for key, value in list(self.states.items()):
                if now - value[0] > 300:
                    del self.states[key]
            if source not in self.states and len(self.states) >= 128:
                del self.states[min(self.states, key=lambda k: self.states[k][0])]
            last, old_context, rules = self.states.get(source, (now, context, {}))
            if old_context != context or now - last > self.max_gap:
                rules = {}
            raw = {(a["rule"], a["class_name"]): a for a in evaluation["alerts"]}
            enabled = {
                (rule, name) for rule, field in (
                    ("quantity_total", "quantity_alert_at"),
                    ("max_layers", "max_layers_allowed"))
                for name, limit in evaluation.get(field, {}).items() if limit > 0
            }
            confirmed, pending = [], []
            for key in sorted(enabled):
                hits, misses, active, previous = rules.get(key, (0, 0, False, None))
                if key in raw:
                    hits, misses, previous = hits + 1, 0, raw[key]
                    active = active or hits >= self.confirm
                else:
                    hits, misses = 0, misses + 1
                    if misses >= self.clear:
                        active = False
                rules[key] = (hits, misses, active, previous)
                if active:
                    confirmed.append({**previous, "clearing": key not in raw,
                                      "clear_frames": min(misses, self.clear)})
                elif hits:
                    pending.append({**raw[key], "frames": hits, "required": self.confirm})
            self.states[source] = (now, context, {k:v for k,v in rules.items() if k in enabled})
            return {**evaluation, "raw_alerts": evaluation["alerts"], "alerts": confirmed,
                    "pending_alerts": pending}
