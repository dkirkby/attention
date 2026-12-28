from . import astro, echoes, heartbeat, music, text

CANDIDATES = {m.SPEC.name: m for m in (heartbeat, music, echoes, astro, text)}
# Per domain, the preferred candidate first (PLAN.md section 2).
DOMAINS = {"audio": ("heartbeat", "music", "echoes"), "image": ("astro",), "text": ("text",)}
