"""Duolingo Board Presentation — Learner Disengagement Prediction.

Light theme · projector-optimised · Duolingo-branded · SKILL-TASTE compliant.

Run:
    source .venv/bin/activate
    python presentation.py
    # open http://127.0.0.1:8050

Navigate with ← → arrow keys or Prev / Next buttons.
"""

import dash
from dash import Input, Output, State, clientside_callback, dcc, html
import plotly.graph_objects as go

# ── Duolingo brand · light theme (projector-safe) ─────────────────────────────
GREEN    = "#58CC02"
DKGREEN  = "#3D9A00"   # darker for text on white
BLUE     = "#1476B8"   # readable on white
RED      = "#C9363E"   # readable on white
ORANGE   = "#B86D00"   # readable on white

BG       = "#FFFFFF"
SURFACE  = "#F5FAF0"   # light green-tinted surface
CARD     = "#FAFAF7"
TEXT     = "#111827"   # near-black (never pure black)
DIM      = "#4B5563"   # mid-gray — readable on projector
BORDER   = "#D6ECC0"

GREEN_BG = "#EBF7D8"
BLUE_BG  = "#E4F3FC"
RED_BG   = "#FCE8E8"
ORG_BG   = "#FEF5E4"

FONT = "'Outfit', 'Cabinet Grotesk', -apple-system, sans-serif"

CHART = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=TEXT, family=FONT),
    margin=dict(l=44, r=20, t=44, b=36),
    xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER,
               tickfont=dict(color=DIM, size=12)),
    yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER,
               tickfont=dict(color=DIM, size=12)),
)


def card(children, extra=None):
    s = dict(background=CARD, borderRadius="16px", padding="22px",
             border=f"1px solid {BORDER}",
             boxShadow="0 1px 6px rgba(0,0,0,0.04)")
    if extra:
        s.update(extra)
    return html.Div(children, style=s)


def label_tag(text):
    return html.Div(text, style=dict(
        display="inline-block", color=DKGREEN,
        fontSize="10px", fontWeight="900",
        letterSpacing="3px", marginBottom="14px",
        textTransform="uppercase",
        borderBottom=f"2px solid {GREEN}", paddingBottom="3px",
    ))


def hero_num(value, label, color=DKGREEN, sub=None, delay=0):
    return html.Div([
        html.Div(value, style=dict(
            fontSize="clamp(34px,3.8vw,52px)", fontWeight="900",
            color=color, lineHeight="1", fontFamily=FONT, letterSpacing="-1px",
        )),
        html.Div(label, style=dict(
            fontSize="12px", color=DIM, marginTop="6px", fontWeight="600",
        )),
        *([html.Div(sub, style=dict(
            fontSize="10px", color=color,
            marginTop="3px", fontWeight="700",
        ))] if sub else []),
    ], style=dict(
        textAlign="center",
        animation=f"statFadeUp 300ms cubic-bezier(0.23,1,0.32,1) {delay}ms both",
    ))


def vdivider():
    return html.Div(style=dict(
        width="1px", background=BORDER,
        margin="0 20px", alignSelf="stretch",
    ))


def dot(color=GREEN):
    return html.Div(style=dict(
        width="8px", height="8px", borderRadius="50%",
        background=color, marginRight="10px",
        marginTop="5px", flexShrink="0",
    ))


def vbar(color=GREEN):
    return html.Div(style=dict(
        width="3px", borderRadius="2px", background=color,
        marginRight="14px", alignSelf="stretch", flexShrink="0",
        minHeight="36px",
    ))


# ── Slide 0: COVER ─────────────────────────────────────────────────────────────
def slide_cover():
    return html.Div([
        # ── Left: text (55%)
        html.Div([
            html.Div(style=dict(
                width="5px", height="80px", background=GREEN,
                borderRadius="3px", marginBottom="32px",
            )),
            html.H1("Duolingo", style=dict(
                fontSize="clamp(60px,9vw,96px)", fontWeight="900",
                color=GREEN, lineHeight="0.92",
                margin="0 0 18px 0", fontFamily=FONT, letterSpacing="-4px",
            )),
            html.Div("Should I stay or should I go.", style=dict(
                fontSize="clamp(18px,2.4vw,30px)", fontWeight="400",
                color=TEXT, fontStyle="italic",
                marginBottom="52px", lineHeight="1.4",
            )),
            html.Div(style=dict(
                width="36px", height="2px",
                background=BORDER, marginBottom="20px",
            )),
            html.Div("Learner Disengagement Prediction · 2026", style=dict(
                color=DIM, fontSize="11px",
                letterSpacing="3px", fontWeight="700",
                textTransform="uppercase",
            )),
        ], style=dict(
            flex="0 0 56%", display="flex",
            flexDirection="column", justifyContent="center",
            padding="40px 48px 40px 64px",
        )),

        # ── Right: green panel with stat (44%)
        html.Div([
            html.Div(style=dict(
                position="absolute",
                width="340px", height="340px", borderRadius="50%",
                background="#C8F090", opacity="0.4",
                top="50%", left="50%",
                transform="translate(-50%,-50%)",
            )),
            html.Div(style=dict(
                position="absolute",
                width="180px", height="180px", borderRadius="50%",
                background=GREEN, opacity="0.12",
                bottom="10%", right="-40px",
            )),
            html.Div([
                html.Div("500M+", style=dict(
                    fontSize="clamp(42px,6vw,68px)", fontWeight="900",
                    color=DKGREEN, lineHeight="1",
                    fontFamily=FONT, letterSpacing="-2px",
                )),
                html.Div("users worldwide", style=dict(
                    fontSize="13px", color=DKGREEN,
                    fontWeight="700", marginTop="10px",
                    letterSpacing="2px", textTransform="uppercase",
                    opacity="0.75",
                )),
            ], style=dict(
                position="relative", zIndex="1",
                textAlign="center",
            )),
        ], style=dict(
            flex="0 0 44%", background=GREEN_BG,
            display="flex", alignItems="center",
            justifyContent="center", overflow="hidden",
            position="relative",
        )),
    ], style=dict(display="flex", height="100%", overflow="hidden"))


# ── Slide 1: ABOUT DUOLINGO + STREAK LOGIC ────────────────────────────────────
def slide_about():
    day_seq = [
        ("Mon", "+1", GREEN, GREEN_BG),
        ("Tue", "+2", GREEN, GREEN_BG),
        ("Wed", "+3", GREEN, GREEN_BG),
        ("Thu",  "0", RED,   RED_BG),
    ]
    rules = [
        (GREEN,  "Complete at least one lesson per day"),
        (BLUE,   "Each consecutive day adds +1 to your streak"),
        (BLUE,   "Streak Freeze auto-activates if available — 1 freeze = 1 missed day protected"),
        (RED,    "No Streak Freeze: streak resets to 0"),
    ]

    return html.Div([
        label_tag("ABOUT DUOLINGO"),
        html.H2("The streak is the product.", style=dict(
            fontSize="clamp(20px,2.8vw,40px)", fontWeight="900",
            color=TEXT, lineHeight="1.2",
            margin="0 0 20px 0", fontFamily=FONT,
        )),

        html.Div([
            # Left
            html.Div([
                card([
                    label_tag("WHAT IS DUOLINGO"),
                    html.P(
                        "The world's most popular language learning app — 500M+ users, "
                        "40+ languages. Duolingo converts language practice into a daily "
                        "habit through gamification: XP, leaderboards, and the streak.",
                        style=dict(color=DIM, fontSize="13px",
                                   lineHeight="1.7", margin="0"),
                    ),
                ], extra=dict(marginBottom="12px", background=SURFACE)),

                card([
                    label_tag("HOW THE STREAK WORKS"),
                    html.Div([
                        *[html.Div([
                            html.Div(streak, style=dict(
                                fontSize="20px", fontWeight="900",
                                color=color, lineHeight="1", fontFamily=FONT,
                            )),
                            html.Div(day, style=dict(
                                color=DIM, fontSize="10px", fontWeight="700",
                                marginTop="5px", textTransform="uppercase",
                                letterSpacing="1px",
                            )),
                        ], style=dict(
                            flex="1", textAlign="center",
                            background=bg, borderRadius="10px",
                            padding="12px 4px",
                            border=f"1.5px solid {color}",
                        )) for day, streak, color, bg in day_seq],
                    ], style=dict(display="flex", gap="8px", marginBottom="14px")),

                    html.Div("Thursday is missed — what happens?", style=dict(
                        color=DIM, fontSize="11px", fontWeight="700",
                        letterSpacing="0.5px", textAlign="center",
                        marginBottom="12px",
                    )),

                    html.Div([
                        html.Div([
                            html.Div("FREEZE", style=dict(
                                color=BLUE, fontWeight="900",
                                fontSize="11px", letterSpacing="2px",
                                marginBottom="6px",
                            )),
                            html.Div("Shield auto-activates", style=dict(
                                color=DIM, fontSize="11px", marginBottom="6px",
                            )),
                            html.Div("Streak preserved", style=dict(
                                color=DKGREEN, fontSize="12px", fontWeight="700",
                            )),
                        ], style=dict(
                            flex="1", textAlign="center",
                            background=BLUE_BG, borderRadius="12px",
                            padding="14px", border=f"1.5px solid {BLUE}",
                        )),
                        html.Div("OR", style=dict(
                            color=DIM, fontWeight="900", fontSize="11px",
                            alignSelf="center", padding="0 10px",
                        )),
                        html.Div([
                            html.Div("RESET", style=dict(
                                color=RED, fontWeight="900",
                                fontSize="11px", letterSpacing="2px",
                                marginBottom="6px",
                            )),
                            html.Div("No freeze available", style=dict(
                                color=DIM, fontSize="11px", marginBottom="6px",
                            )),
                            html.Div("Back to 0", style=dict(
                                color=RED, fontSize="12px", fontWeight="700",
                            )),
                        ], style=dict(
                            flex="1", textAlign="center",
                            background=RED_BG, borderRadius="12px",
                            padding="14px", border=f"1.5px solid {RED}",
                        )),
                    ], style=dict(display="flex", alignItems="stretch")),
                ], extra=dict(background=SURFACE)),
            ], style=dict(flex="1.2")),

            # Right
            card([
                label_tag("STREAK RULES"),
                *[html.Div([
                    dot(color),
                    html.Div(text, style=dict(
                        color=RED if color == RED else TEXT,
                        fontSize="13px", lineHeight="1.55",
                        fontWeight="700" if color == RED else "500",
                    )),
                ], style=dict(
                    display="flex", alignItems="flex-start",
                    marginBottom="14px",
                )) for color, text in rules],

                html.Div(style=dict(borderTop=f"1px solid {BORDER}", margin="14px 0")),

                html.Div(
                    "Losing a streak is one of the strongest signals of disengagement "
                    "— and exactly what our model is built to prevent.",
                    style=dict(
                        color=DIM, fontSize="12px",
                        lineHeight="1.7", fontStyle="italic",
                    ),
                ),
            ], extra=dict(flex="0.85", background=SURFACE)),
        ], style=dict(display="flex", gap="14px", flex="1")),
    ], style=dict(
        display="flex", flexDirection="column",
        height="100%", padding="14px 64px 12px",
    ))


# ── Slide 3: THE QUESTION ──────────────────────────────────────────────────────
def slide_question():
    return html.Div([
        # Left: headline
        html.Div([
            label_tag("THE QUESTION"),
            html.H2([
                "Identify at-risk learners\n",
                html.Span("before they quit.", style=dict(color=GREEN)),
            ], style=dict(
                fontSize="clamp(26px,3.5vw,50px)", fontWeight="900",
                color=TEXT, lineHeight="1.15",
                whiteSpace="pre-line", margin="0 0 20px 0",
                fontFamily=FONT,
            )),
            html.P(
                "A neural network trained on rolling 3-day behavioral sequences "
                "that flags disengaging learners with 82% precision — "
                "validated on 115,222 real Duolingo users.",
                style=dict(
                    color=DIM, fontSize="15px", maxWidth="400px",
                    lineHeight="1.75", margin="0", fontWeight="500",
                ),
            ),
        ], style=dict(
            flex="1", display="flex",
            flexDirection="column", justifyContent="center",
            paddingRight="48px",
        )),

        # Right: 2×2 stats grid (asymmetric, not 3-col equal)
        html.Div([
            html.Div([
                card([hero_num("115K",  "Learners analyzed",      DKGREEN, delay=0)],
                     extra=dict(flex="1", background=GREEN_BG,
                                border=f"1px solid {BORDER}")),
                card([hero_num("12.8M", "Learning events",        BLUE,   delay=80)],
                     extra=dict(flex="1", background=BLUE_BG,
                                border=f"1px solid {BLUE}25")),
            ], style=dict(display="flex", gap="12px", marginBottom="12px")),
            html.Div([
                card([hero_num("64.5%", "At-risk catch rate", ORANGE,
                               "Recall", delay=160)],
                     extra=dict(flex="1", background=ORG_BG,
                                border=f"1px solid {ORANGE}30")),
                card([hero_num("81.8%", "Prediction precision", DKGREEN,
                               "+11pp vs. baseline", delay=240)],
                     extra=dict(flex="1", background=GREEN_BG,
                                border=f"1px solid {BORDER}")),
            ], style=dict(display="flex", gap="12px")),
        ], style=dict(flex="1")),
    ], style=dict(
        display="flex", height="100%",
        padding="12px 64px", gap="32px",
    ))


# ── Slide 4: THE CHALLENGE ─────────────────────────────────────────────────────
def slide_challenge():
    signals = [
        ("Practice intensity",  "Daily sessions  ·  unique words  ·  mean recall"),
        ("Struggle signals",    "Recall trend  ·  words below 50% recall"),
        ("Engagement rhythm",   "Gap since last session  ·  streak length"),
        ("Lifecycle stage",     "Days active  ·  days since first session"),
    ]

    return html.Div([
        label_tag("THE CHALLENGE"),
        html.H2(
            "Every day, millions of learners decide\nwhether to open Duolingo again.",
            style=dict(
                fontSize="clamp(20px,2.6vw,38px)", fontWeight="900",
                color=TEXT, whiteSpace="pre-line", lineHeight="1.2",
                margin="0 0 20px 0", fontFamily=FONT,
            )
        ),

        html.Div([
            # Left: pipeline flow (asymmetric: wider input, narrower output)
            html.Div([
                card([
                    label_tag("HOW IT WORKS"),
                    html.Div([
                        # Step 1 (wider)
                        html.Div([
                            html.Div("INPUT", style=dict(
                                color=BLUE, fontWeight="900",
                                fontSize="9px", letterSpacing="2px",
                                marginBottom="6px",
                            )),
                            html.Div("3 days of behavior", style=dict(
                                color=TEXT, fontWeight="800",
                                fontSize="13px", lineHeight="1.3",
                            )),
                            html.Div("Daily sessions, recall,\nstreaks, gaps", style=dict(
                                color=DIM, fontSize="11px",
                                marginTop="4px", whiteSpace="pre-line",
                                lineHeight="1.4",
                            )),
                        ], style=dict(
                            flex="1.4", background=BLUE_BG,
                            borderRadius="12px", padding="14px",
                            border=f"1.5px solid {BLUE}40",
                        )),

                        html.Div("→", style=dict(
                            color=BORDER, fontWeight="900",
                            fontSize="20px", alignSelf="center",
                            padding="0 10px", flexShrink="0",
                        )),

                        # Step 2
                        html.Div([
                            html.Div("MODEL", style=dict(
                                color=DKGREEN, fontWeight="900",
                                fontSize="9px", letterSpacing="2px",
                                marginBottom="6px",
                            )),
                            html.Div("LSTM", style=dict(
                                color=TEXT, fontWeight="800",
                                fontSize="13px",
                            )),
                            html.Div("2-layer recurrent\nneural network", style=dict(
                                color=DIM, fontSize="11px",
                                marginTop="4px", whiteSpace="pre-line",
                                lineHeight="1.4",
                            )),
                        ], style=dict(
                            flex="1", background=GREEN_BG,
                            borderRadius="12px", padding="14px",
                            border=f"1.5px solid {GREEN}50",
                        )),

                        html.Div("→", style=dict(
                            color=BORDER, fontWeight="900",
                            fontSize="20px", alignSelf="center",
                            padding="0 10px", flexShrink="0",
                        )),

                        # Step 3 (narrower)
                        html.Div([
                            html.Div("OUTPUT", style=dict(
                                color=ORANGE, fontWeight="900",
                                fontSize="9px", letterSpacing="2px",
                                marginBottom="6px",
                            )),
                            html.Div("Returns within\n3 days?", style=dict(
                                color=TEXT, fontWeight="800",
                                fontSize="13px", whiteSpace="pre-line",
                                lineHeight="1.3",
                            )),
                            html.Div("YES / NO", style=dict(
                                color=ORANGE, fontSize="11px",
                                fontWeight="700", marginTop="6px",
                            )),
                        ], style=dict(
                            flex="0.9", background=ORG_BG,
                            borderRadius="12px", padding="14px",
                            border=f"1.5px solid {ORANGE}40",
                        )),
                    ], style=dict(display="flex", alignItems="stretch")),
                ], extra=dict(marginBottom="12px", background=SURFACE)),

                card([
                    html.Div([
                        html.Div([
                            html.Div("59,825", style=dict(
                                fontSize="40px", fontWeight="900",
                                color=DKGREEN, lineHeight="1",
                                fontFamily=FONT, letterSpacing="-1px",
                            )),
                            html.Div("prediction windows", style=dict(
                                color=DIM, fontSize="12px",
                                fontWeight="600", marginTop="4px",
                            )),
                        ]),
                        vdivider(),
                        html.Div([
                            html.Div([
                                dot(BLUE),
                                html.Div("Early windows → Train set", style=dict(
                                    color=TEXT, fontSize="12px", fontWeight="600",
                                )),
                            ], style=dict(display="flex", alignItems="center",
                                          marginBottom="8px")),
                            html.Div([
                                dot(ORANGE),
                                html.Div("Late windows → Test set (future only)", style=dict(
                                    color=TEXT, fontSize="12px", fontWeight="600",
                                )),
                            ], style=dict(display="flex", alignItems="center")),
                        ]),
                    ], style=dict(display="flex", alignItems="center")),
                ], extra=dict(background=SURFACE, flex="1")),
            ], style=dict(flex="1.3", display="flex", flexDirection="column")),

            # Right: signals
            card([
                label_tag("BEHAVIORAL SIGNALS"),
                *[html.Div([
                    vbar(GREEN),
                    html.Div([
                        html.Div(name, style=dict(
                            color=TEXT, fontWeight="700", fontSize="13px",
                        )),
                        html.Div(desc, style=dict(
                            color=DIM, fontSize="11px", marginTop="2px",
                        )),
                    ]),
                ], style=dict(
                    display="flex", alignItems="flex-start",
                    marginBottom="14px",
                )) for name, desc in signals],
            ], extra=dict(flex="0.85", background=SURFACE)),
        ], style=dict(display="flex", gap="14px", flex="1")),
    ], style=dict(
        display="flex", flexDirection="column",
        height="100%", padding="14px 64px 12px",
    ))


# ── Slide 5: METHODOLOGY INTEGRITY ────────────────────────────────────────────
def slide_integrity():
    steps = [
        ("Rolling windows",    "Equal 3-day sequences per learner — no history-length bias"),
        ("Temporal split",     "Train on early data, test on strictly future windows only"),
        ("Future-only labels", "Prediction target always looks forward from the input window"),
    ]

    return html.Div([
        label_tag("METHODOLOGY INTEGRITY"),
        html.H2(
            "We found a flaw. We fixed it.\nThat's the real result.",
            style=dict(
                fontSize="clamp(20px,2.8vw,40px)", fontWeight="900",
                color=TEXT, whiteSpace="pre-line", lineHeight="1.2",
                margin="0 0 20px 0", fontFamily=FONT,
            )
        ),

        html.Div([
            html.Div([
                card([
                    label_tag("THE DATA ARTIFACT"),
                    html.P(
                        "83% of apparent accuracy came from a structural bias — not behavioral signal. "
                        "Learners with fewer sessions were disproportionately labeled 'churned' "
                        "simply because their histories were shorter.",
                        style=dict(color=DIM, fontSize="12px", lineHeight="1.7",
                                   margin="0 0 14px 0"),
                    ),
                    html.Div([
                        html.Div([
                            html.Div("2 sessions", style=dict(
                                color=DIM, fontSize="10px", fontWeight="600")),
                            html.Div(style=dict(
                                height="6px", background=RED, borderRadius="3px",
                                width="25%", margin="5px 0")),
                            html.Div("CHURN", style=dict(
                                color=RED, fontSize="9px", fontWeight="900",
                                letterSpacing="1px")),
                        ], style=dict(flex="1", background=RED_BG, borderRadius="8px",
                                      padding="10px 12px", border=f"1px solid {RED}20")),
                        html.Div("vs", style=dict(
                            color=DIM, fontSize="10px", alignSelf="center",
                            padding="0 10px", fontWeight="700")),
                        html.Div([
                            html.Div("7 sessions", style=dict(
                                color=DIM, fontSize="10px", fontWeight="600")),
                            html.Div(style=dict(
                                height="6px", background=GREEN, borderRadius="3px",
                                width="70%", margin="5px 0")),
                            html.Div("STAY", style=dict(
                                color=DKGREEN, fontSize="9px", fontWeight="900",
                                letterSpacing="1px")),
                        ], style=dict(flex="1", background=GREEN_BG, borderRadius="8px",
                                      padding="10px 12px", border=f"1px solid {GREEN}30")),
                    ], style=dict(display="flex", alignItems="center")),
                    html.Div("History length ≠ churn behavior", style=dict(
                        color=RED, fontSize="10px", fontWeight="700",
                        textAlign="center", marginTop="8px",
                    )),
                ], extra=dict(marginBottom="10px", background=RED_BG,
                               border=f"1px solid {RED}30")),

                card([
                    label_tag("CLEAN METHODOLOGY"),
                    *[html.Div([
                        html.Div(f"0{i + 1}", style=dict(
                            minWidth="22px", height="22px", borderRadius="50%",
                            background=GREEN_BG, border=f"1.5px solid {GREEN}",
                            display="flex", alignItems="center", justifyContent="center",
                            fontSize="10px", fontWeight="900", color=DKGREEN,
                            flexShrink="0", marginRight="10px",
                        )),
                        html.Div([
                            html.Div(title, style=dict(
                                color=TEXT, fontWeight="700", fontSize="12px")),
                            html.Div(desc, style=dict(
                                color=DIM, fontSize="11px", marginTop="2px")),
                        ]),
                    ], style=dict(display="flex", alignItems="flex-start",
                                  marginBottom="10px"))
                      for i, (title, desc) in enumerate(steps)],
                ], extra=dict(flex="1", background=GREEN_BG,
                               border=f"1px solid {GREEN}40")),
            ], style=dict(flex="1.1", display="flex", flexDirection="column")),

            html.Div([
                card([
                    html.Div([
                        vbar(RED),
                        html.Div([
                            html.Div("What we found", style=dict(
                                color=RED, fontWeight="900",
                                fontSize="13px", marginBottom="6px",
                            )),
                            html.Div(
                                "Learners with shorter histories were structurally "
                                "more likely to churn. The model learned sequence "
                                "length — not behavior.",
                                style=dict(color=DIM, fontSize="12px",
                                           lineHeight="1.65"),
                            ),
                        ]),
                    ], style=dict(display="flex")),
                ], extra=dict(marginBottom="10px", background=RED_BG,
                               border=f"1px solid {RED}30")),

                card([
                    html.Div([
                        vbar(GREEN),
                        html.Div([
                            html.Div("What we did", style=dict(
                                color=DKGREEN, fontWeight="900",
                                fontSize="13px", marginBottom="6px",
                            )),
                            html.Div(
                                "Rebuilt with rolling windows, strictly future labels, "
                                "and temporal train/test split. Clean methodology.",
                                style=dict(color=DIM, fontSize="12px",
                                           lineHeight="1.65"),
                            ),
                        ]),
                    ], style=dict(display="flex")),
                ], extra=dict(marginBottom="10px", background=GREEN_BG,
                               border=f"1px solid {GREEN}40")),

                card([
                    html.Div("Lower number.", style=dict(
                        color=DKGREEN, fontWeight="900",
                        fontSize="20px", marginBottom="4px",
                    )),
                    html.Div("Stronger result.", style=dict(
                        color=TEXT, fontWeight="700",
                        fontSize="15px", marginBottom="8px",
                    )),
                    html.Div(
                        "Trustworthy predictions beat impressive-looking ones.",
                        style=dict(color=DIM, fontSize="12px"),
                    ),
                ], extra=dict(border=f"2px solid {GREEN}",
                               background=GREEN_BG)),
            ], style=dict(flex="1", display="flex", flexDirection="column")),
        ], style=dict(display="flex", gap="14px", flex="1")),
    ], style=dict(
        display="flex", flexDirection="column",
        height="100%", padding="14px 64px 12px",
    ))


# ── Slide 6: FINAL RESULTS ─────────────────────────────────────────────────────
def slide_results():
    fig_prec = go.Figure()
    fig_prec.add_trace(go.Bar(
        x=["Flags raised", "Correct flags"],
        y=[100, 81.8],
        marker_color=[BLUE_BG, GREEN_BG],
        marker_line=dict(color=[BLUE, GREEN], width=1.5),
        text=["100 flagged", "82 correct"],
        textposition="outside",
        textfont=dict(color=TEXT, size=12, family=FONT),
        width=0.45,
    ))
    fig_prec.update_layout(**{
        **CHART,
        'height': 200,
        'yaxis': dict(range=[0, 148], showticklabels=False,
                      gridcolor="rgba(0,0,0,0)", zerolinecolor="rgba(0,0,0,0)"),
        'xaxis': dict(gridcolor="rgba(0,0,0,0)", zerolinecolor="rgba(0,0,0,0)",
                      tickfont=dict(color=TEXT, size=12)),
        'showlegend': False,
        'title': dict(text="Precision — 82 of 100 flags hit a real at-risk learner",
                      font=dict(size=11, color=DIM)),
    })

    fig_rec = go.Figure()
    fig_rec.add_trace(go.Bar(
        x=["Missed", "Caught"],
        y=[35.5, 64.5],
        marker_color=[RED_BG, GREEN_BG],
        marker_line=dict(color=[RED, GREEN], width=1.5),
        text=["35 missed", "65 caught"],
        textposition="outside",
        textfont=dict(color=TEXT, size=12, family=FONT),
        width=0.45,
    ))
    fig_rec.update_layout(**{
        **CHART,
        'height': 200,
        'yaxis': dict(range=[0, 105], showticklabels=False,
                      gridcolor="rgba(0,0,0,0)", zerolinecolor="rgba(0,0,0,0)"),
        'xaxis': dict(gridcolor="rgba(0,0,0,0)", zerolinecolor="rgba(0,0,0,0)",
                      tickfont=dict(color=TEXT, size=12)),
        'showlegend': False,
        'title': dict(text="Recall — 65 of every 100 at-risk learners are flagged",
                      font=dict(size=11, color=DIM)),
    })

    return html.Div([
        label_tag("FINAL RESULTS"),
        html.H2("Detect disengagement before it happens.", style=dict(
            fontSize="clamp(20px,2.8vw,40px)", fontWeight="900",
            color=TEXT, lineHeight="1.2",
            margin="0 0 18px 0", fontFamily=FONT,
        )),

        html.Div([
            html.Div([
                html.Div([
                    hero_num("0.699", "AUC", DKGREEN, "Discriminative power"),
                    vdivider(),
                    hero_num("81.8%", "Precision", ORANGE, "+11pp vs. no model"),
                    vdivider(),
                    hero_num("64.5%", "Recall", BLUE, "2 in 3 caught"),
                ], style=dict(
                    display="flex", alignItems="center",
                    background=SURFACE, borderRadius="16px",
                    padding="20px 28px", border=f"1px solid {BORDER}",
                    marginBottom="12px",
                )),
                card([dcc.Graph(figure=fig_prec, config=dict(displayModeBar=False))],  # type: ignore[arg-type]
                     extra=dict(background=SURFACE)),
            ], style=dict(flex="1.3", display="flex", flexDirection="column", gap="12px")),

            html.Div([
                card([dcc.Graph(figure=fig_rec, config=dict(displayModeBar=False))],  # type: ignore[arg-type]
                     extra=dict(marginBottom="12px", background=SURFACE)),
                card([
                    label_tag("MODEL"),
                    html.Div("LSTM", style=dict(
                        color=DKGREEN, fontWeight="900",
                        fontSize="22px", lineHeight="1",
                        marginBottom="4px", fontFamily=FONT,
                    )),
                    html.Div("2-layer recurrent neural network",
                             style=dict(color=DIM, fontSize="12px")),
                    html.Div(style=dict(borderTop=f"1px solid {BORDER}",
                                        margin="12px 0")),
                    *[html.Div(item, style=dict(
                        color=TEXT, fontWeight="600",
                        fontSize="12px", marginBottom="6px",
                    )) for item in [
                        "11 behavioral features",
                        "3-day rolling input window",
                        "Tested on held-out future data",
                    ]],
                ], extra=dict(background=SURFACE)),
            ], style=dict(flex="1", display="flex", flexDirection="column")),
        ], style=dict(display="flex", gap="14px", flex="1")),
    ], style=dict(
        display="flex", flexDirection="column",
        height="100%", padding="14px 64px 12px",
    ))


# ── Slide 7: THE OPPORTUNITY ───────────────────────────────────────────────────
def slide_opportunity():
    actions = [
        (GREEN,  "Precision re-engagement",
         "Flag the 65% of at-risk learners with 82% accuracy. "
         "Trigger smarter push notifications — not blanket campaigns."),
        (BLUE,   "Scalable to production",
         "The architecture is ready. Add months of data and a subscription "
         "retention signal for a fully deployable churn prevention system."),
        (ORANGE, "Measurable experimentation",
         "A/B test re-engagement strategies against a risk-scored cohort. "
         "Directly measure impact on Day-7 and Day-30 retention."),
    ]

    return html.Div([
        label_tag("THE OPPORTUNITY"),
        html.H2("From prediction to action.", style=dict(
            fontSize="clamp(28px,4vw,54px)", fontWeight="900",
            color=TEXT, lineHeight="1.15",
            margin="0 0 24px 0", fontFamily=FONT,
        )),

        html.Div([
            # Left: action items with left-bar (not 3 equal cards)
            html.Div([
                *[card([
                    html.Div([
                        vbar(color),
                        html.Div([
                            html.Div(title, style=dict(
                                color=DKGREEN if color == GREEN else color,
                                fontWeight="900",
                                fontSize="14px", marginBottom="6px",
                            )),
                            html.Div(body, style=dict(
                                color=DIM, fontSize="12px", lineHeight="1.65",
                            )),
                        ]),
                    ], style=dict(display="flex")),
                ], extra=dict(marginBottom="10px", background=SURFACE))
                  for color, title, body in actions],
            ], style=dict(flex="1.3")),

            # Right: proof numbers
            card([
                label_tag("WHAT WE PROVED"),

                html.Div("64.5%", style=dict(
                    fontSize="52px", fontWeight="900",
                    color=DKGREEN, lineHeight="1",
                    fontFamily=FONT, letterSpacing="-2px",
                )),
                html.Div("of at-risk learners caught", style=dict(
                    color=DIM, fontSize="12px",
                    fontWeight="600", marginTop="4px",
                )),
                html.Div("Recall — 115K users, future split", style=dict(
                    color=DKGREEN, fontSize="10px",
                    fontWeight="700", marginTop="2px",
                )),

                html.Div(style=dict(height="18px")),

                html.Div("81.8%", style=dict(
                    fontSize="52px", fontWeight="900",
                    color=ORANGE, lineHeight="1",
                    fontFamily=FONT, letterSpacing="-2px",
                )),
                html.Div("prediction precision", style=dict(
                    color=DIM, fontSize="12px",
                    fontWeight="600", marginTop="4px",
                )),
                html.Div("+11pp over no-model baseline", style=dict(
                    color=ORANGE, fontSize="10px",
                    fontWeight="700", marginTop="2px",
                )),

                html.Div(style=dict(borderTop=f"1px solid {BORDER}",
                                    margin="18px 0 14px")),

                *[html.Div([
                    dot(GREEN),
                    html.Div(text, style=dict(color=DIM, fontSize="12px")),
                ], style=dict(display="flex", alignItems="flex-start",
                               marginBottom="6px"))
                  for text in [
                      "Built on real Duolingo data (115K users)",
                      "Validated on held-out future windows",
                      "Methodology audited and corrected",
                  ]],
            ], extra=dict(flex="0.85", background=SURFACE)),
        ], style=dict(display="flex", gap="16px", flex="1")),
    ], style=dict(
        display="flex", flexDirection="column",
        height="100%", padding="14px 64px 12px",
    ))


SLIDES = [slide_cover, slide_about, slide_question, slide_challenge,
          slide_integrity, slide_results, slide_opportunity]
SLIDE_LABELS = ["Cover", "About", "The Question", "The Challenge",
                "Integrity", "Results", "Opportunity"]
N = len(SLIDES)

# ── App ────────────────────────────────────────────────────────────────────────

app = dash.Dash(__name__, title="Learner Retention Intelligence — Duolingo")

app.index_string = """<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800;900&display=swap" rel="stylesheet">
        <style>
            * { box-sizing: border-box; }
            body { background: #FFFFFF; }

            @keyframes slideIn {
                from { opacity: 0; transform: translateY(10px); }
                to   { opacity: 1; transform: translateY(0);    }
            }
            @keyframes statFadeUp {
                from { opacity: 0; transform: translateY(14px); }
                to   { opacity: 1; transform: translateY(0);    }
            }

            #nxt {
                transition: background-color 160ms cubic-bezier(0.23,1,0.32,1),
                            transform       160ms cubic-bezier(0.23,1,0.32,1);
            }
            #nxt:hover  { background-color: #3D9A00 !important; }
            #nxt:active { transform: scale(0.97) !important; }

            #prev {
                transition: background-color 160ms cubic-bezier(0.23,1,0.32,1),
                            border-color     160ms cubic-bezier(0.23,1,0.32,1),
                            color            160ms cubic-bezier(0.23,1,0.32,1),
                            transform        160ms cubic-bezier(0.23,1,0.32,1);
            }
            #prev:hover  { border-color: #111827 !important;
                           color: #111827 !important; }
            #prev:active { transform: scale(0.97) !important; }
        </style>
        {%css%}
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>"""

app.layout = html.Div([
    dcc.Store(id="slide", data=0),
    dcc.Store(id="anim-store", data=0),
    dcc.Interval(id="_boot", interval=10**9, n_intervals=0),

    # Top bar
    html.Div([
        html.Div([
            html.Span("Duolingo", style=dict(
                color=GREEN, fontSize="13px",
                fontWeight="900", marginRight="8px",
                letterSpacing="-0.5px",
            )),
            html.Span("·  Learner Retention Intelligence", style=dict(
                color=DIM, fontSize="12px",
                fontWeight="600",
            )),
        ]),
        html.Div(id="counter", style=dict(
            color=DIM, fontSize="12px", fontWeight="700",
        )),
    ], style=dict(
        display="flex", justifyContent="space-between", alignItems="center",
        padding="10px 48px",
        borderBottom=f"1px solid {BORDER}",
        background=BG,
    )),

    # Slide content
    html.Div(id="content", style=dict(
        flex="1", overflow="hidden", minHeight="0",
        background=BG,
    )),

    # Bottom bar
    html.Div([
        html.Div(id="dots", style=dict(
            display="flex", gap="8px", alignItems="center",
        )),
        html.Div([
            html.Div(id="label", style=dict(
                color=DIM, fontSize="11px", fontWeight="800",
                letterSpacing="2px", marginRight="20px",
                textTransform="uppercase",
            )),
            html.Button("← PREV", id="prev", n_clicks=0, style=dict(
                background="transparent", border=f"1px solid {BORDER}",
                color=DIM, padding="8px 20px", borderRadius="8px",
                cursor="pointer", fontSize="11px", letterSpacing="1px",
                marginRight="8px", fontWeight="700", fontFamily=FONT,
            )),
            html.Button("NEXT →", id="nxt", n_clicks=0, style=dict(
                background=GREEN, border="none", color="#FFFFFF",
                padding="8px 20px", borderRadius="8px",
                cursor="pointer", fontSize="11px", letterSpacing="1px",
                fontWeight="900", fontFamily=FONT,
            )),
        ], style=dict(display="flex", alignItems="center")),
    ], style=dict(
        display="flex", justifyContent="space-between", alignItems="center",
        padding="10px 48px",
        borderTop=f"1px solid {BORDER}",
        background=BG,
    )),

], style=dict(
    fontFamily=FONT,
    background=BG, color=TEXT, height="100vh",
    display="flex", flexDirection="column", overflow="hidden",
))

# ── Callbacks ──────────────────────────────────────────────────────────────────

@app.callback(
    Output("slide", "data"),
    Input("prev", "n_clicks"),
    Input("nxt", "n_clicks"),
    State("slide", "data"),
    prevent_initial_call=True,
)
def navigate(_, __, idx):
    from dash import ctx
    return min(idx + 1, N - 1) if ctx.triggered_id == "nxt" else max(idx - 1, 0)


@app.callback(
    Output("content", "children"),
    Output("counter", "children"),
    Output("label", "children"),
    Output("dots", "children"),
    Input("slide", "data"),
)
def render(idx):
    dots = [
        html.Div(style=dict(
            width="8px", height="8px", borderRadius="50%",
            background=GREEN if i == idx else BORDER,
            transform="scale(1.5)" if i == idx else "scale(1)",
            transition="background-color 200ms cubic-bezier(0.23,1,0.32,1), "
                       "transform 200ms cubic-bezier(0.23,1,0.32,1)",
        )) for i in range(N)
    ]
    return SLIDES[idx](), f"{idx + 1} / {N}", SLIDE_LABELS[idx].upper(), dots


clientside_callback(
    """
    function(idx) {
        var el = document.getElementById('content');
        if (el) {
            el.style.animation = 'none';
            el.offsetHeight;
            el.style.animation = 'slideIn 180ms cubic-bezier(0.23,1,0.32,1) both';
        }
        return idx;
    }
    """,
    Output("anim-store", "data"),
    Input("slide", "data"),
)

clientside_callback(
    """
    function(n) {
        if (!window._kbBound) {
            window._kbBound = true;
            document.addEventListener('keydown', function(e) {
                if (e.key === 'ArrowRight') document.getElementById('nxt').click();
                else if (e.key === 'ArrowLeft') document.getElementById('prev').click();
            });
        }
        return window.dash_clientside.no_update;
    }
    """,
    Output("_boot", "n_intervals"),
    Input("_boot", "n_intervals"),
)

if __name__ == "__main__":
    print("\n  ┌─────────────────────────────────────────────────────────┐")
    print("  │  Duolingo · Learner Retention Intelligence              │")
    print("  │  → http://127.0.0.1:8050                               │")
    print("  │  Navigate with  ← →  arrow keys                        │")
    print("  └─────────────────────────────────────────────────────────┘\n")
    app.run(debug=False)
