from . import astro, heartbeat, music, text

CANDIDATES = {m.SPEC.name: m for m in (heartbeat, music, astro, text)}
# Per domain, the preferred candidate first (PLAN.md section 2).
DOMAINS = {"audio": ("heartbeat", "music"), "image": ("astro",), "text": ("text",)}
