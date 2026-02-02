"""
TalentScout - Utility module.
Constants, validation helpers, and shared definitions for the hiring assistant chatbot.
"""

# ---------------------------------------------------------------------------
# Conversation stages (ordered)
# ---------------------------------------------------------------------------
STAGE_GREETING = "greeting"
STAGE_NAME = "name"
STAGE_EMAIL = "email"
STAGE_PHONE = "phone"
STAGE_YEARS_EXP = "years_experience"
STAGE_ROLE = "desired_role"
STAGE_LOCATION = "location"
STAGE_TECH_STACK = "tech_stack"
STAGE_TECHNICAL_QUESTIONS = "technical_questions"
STAGE_CLOSING = "closing"

STAGES_ORDER = [
    STAGE_GREETING,
    STAGE_NAME,
    STAGE_EMAIL,
    STAGE_PHONE,
    STAGE_YEARS_EXP,
    STAGE_ROLE,
    STAGE_LOCATION,
    STAGE_TECH_STACK,
    STAGE_TECHNICAL_QUESTIONS,
    STAGE_CLOSING,
]

# ---------------------------------------------------------------------------
# Allowed tech stack / CSE domains (strict)
# ---------------------------------------------------------------------------
TECH_STACK_OPTIONS = [
    "Full Stack",
    "Data Science",
    "Data Analyst",
    "Python",
    "SQL",
    "ML",
    "Machine Learning",
    "Web Frameworks",
    "Backend",
    "Frontend",
    "DevOps",
    "Cloud",
]

# Normalized mapping for flexible input (lowercase key -> display value)
TECH_STACK_NORMALIZED = {
    "full stack": "Full Stack",
    "data science": "Data Science",
    "data analyst": "Data Analyst",
    "python": "Python",
    "sql": "SQL",
    "ml": "ML",
    "machine learning": "Machine Learning",
    "web frameworks": "Web Frameworks",
    "backend": "Backend",
    "frontend": "Frontend",
    "devops": "DevOps",
    "cloud": "Cloud",
}

# ---------------------------------------------------------------------------
# LLM config
# ---------------------------------------------------------------------------
# Use the exact Ollama model identifier installed on this machine. Updated to the installed tinyllama model.
OLLAMA_MODEL = "tinyllama:latest"

# ---------------------------------------------------------------------------
# Interview config
# ---------------------------------------------------------------------------
NUM_TECHNICAL_QUESTIONS = 5  # will ask 5-6 (inclusive)
MIN_TECH_QUESTIONS = 5
MAX_TECH_QUESTIONS = 6


def get_stage_index(stage: str) -> int:
    """Return the index of a stage in the ordered flow. Returns -1 if unknown."""
    try:
        return STAGES_ORDER.index(stage)
    except ValueError:
        return -1


def next_stage(current: str) -> str | None:
    """Return the next stage after `current`, or None if at end."""
    idx = get_stage_index(current)
    if idx < 0 or idx >= len(STAGES_ORDER) - 1:
        return None
    return STAGES_ORDER[idx + 1]


def parse_tech_stack(raw: str) -> list[str]:
    """
    Parse user input into a list of allowed tech stack domains.
    Accepts comma-separated or space-separated values; case-insensitive.
    Returns only values that match TECH_STACK_OPTIONS (normalized).
    """
    if not raw or not raw.strip():
        return []
    # Split by comma or space, strip, lowercase for lookup
    parts = [p.strip().lower() for p in raw.replace(",", " ").split() if p.strip()]
    result = []
    seen = set()
    for p in parts:
        if p in TECH_STACK_NORMALIZED:
            canonical = TECH_STACK_NORMALIZED[p]
            if canonical not in seen:
                seen.add(canonical)
                result.append(canonical)
    return result


def validate_email(s: str) -> bool:
    """Basic email validation (prototype-level)."""
    if not s or not s.strip():
        return False
    s = s.strip()
    return "@" in s and "." in s and len(s) > 5


def validate_phone(s: str) -> bool:
    """Basic phone validation: digits, spaces, +, -, parentheses allowed."""
    if not s or not s.strip():
        return False
    cleaned = "".join(c for c in s if c.isdigit() or c in " +-()")
    return len([c for c in cleaned if c.isdigit()]) >= 10


def validate_years_experience(s: str) -> tuple[bool, int | None]:
    """
    Validate years of experience. Returns (valid, value).
    Accepts non-negative integers (including 0).
    """
    if not s or not s.strip():
        return False, None
    try:
        val = int(s.strip())
        if val < 0:
            return False, None
        return True, val
    except ValueError:
        return False, None


def normalize_role(s: str) -> str:
    """Return trimmed role string for storage."""
    return (s or "").strip() or ""


def normalize_location(s: str) -> str:
    """Return trimmed location string for storage."""
    return (s or "").strip() or ""
