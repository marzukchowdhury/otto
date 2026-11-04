"""An offline, scripted run of the demo tour, used by ``otto demo --offline``.

No API key needed: a :class:`ScriptedProvider` plays the part of the model so you can watch
Otto's highlight ring, status pill and trajectory logging on the demo site.
"""

from __future__ import annotations

from otto.llm.scripted import ScriptedProvider

OUTREACH = """## Key facts
- Lumen Robotics builds warehouse picking robots that learn new items in minutes.
- CEO: Priya Raman. HQ: Austin, Texas. Founded 2019. About 120 people.
- Raised a $40M Series B led by Northgate Ventures (March 2026).
- Just opened a second fulfilment lab in Rotterdam.

## LinkedIn message
Hi Priya, congrats on the Series B and the new Rotterdam lab! I run operations at Rivera Logistics
and we're exploring robotic picking for our depots. Would love to connect.
"""


def demo_provider() -> ScriptedProvider:
    def say(text: str) -> dict[str, str]:
        return {"status": text}

    steps = [
        [
            {
                "tool": "click",
                "arguments": {
                    "element_id": "@Companies",
                    **say("Heading to the company directory."),
                },
            }
        ],
        [
            {
                "tool": "click",
                "arguments": {
                    "element_id": "@Lumen Robotics",
                    **say("Opening Lumen Robotics' profile."),
                },
            }
        ],
        [
            {
                "tool": "wait",
                "arguments": {
                    "text": "Rotterdam",
                    "seconds": 5,
                    **say("Their news loads late, so I'm giving it a second."),
                },
            }
        ],
        [
            {
                "tool": "save_finding",
                "arguments": {
                    "key": "CEO",
                    "value": "Priya Raman",
                    **say("Noting who runs the company."),
                },
            },
            {
                "tool": "save_finding",
                "arguments": {
                    "key": "Funding",
                    "value": "$40M Series B, March 2026",
                    **say("Saving their latest funding round."),
                },
            },
            {
                "tool": "save_finding",
                "arguments": {
                    "key": "News",
                    "value": "Opened a fulfilment lab in Rotterdam",
                    **say("And the newest headline."),
                },
            },
        ],
        [
            {
                "tool": "write_file",
                "arguments": {
                    "filename": "outreach.md",
                    "content": OUTREACH,
                    **say("Drafting a short, specific LinkedIn note for Priya."),
                },
            }
        ],
        [
            {
                "tool": "click",
                "arguments": {
                    "element_id": "@Partner application",
                    **say("Now over to the partner application."),
                },
            }
        ],
        [
            {
                "tool": "type_text",
                "arguments": {
                    "element_id": "@Full name",
                    "text": "Sam Rivera",
                    **say("Filling in Sam's name."),
                },
            },
            {
                "tool": "type_text",
                "arguments": {
                    "element_id": "@Work email",
                    "text": "sam.rivera@example.com",
                    **say("Adding the work email."),
                },
            },
            {
                "tool": "type_text",
                "arguments": {
                    "element_id": "@Company",
                    "text": "Rivera Logistics",
                    **say("And the company."),
                },
            },
        ],
        [
            {
                "tool": "select_option",
                "arguments": {
                    "element_id": "@role",
                    "option": "Operations",
                    **say("Picking Operations as the role."),
                },
            },
            {"tool": "click", "arguments": {"element_id": "@Continue", **say("On to step two.")}},
        ],
        [
            {
                "tool": "set_checkbox",
                "arguments": {
                    "element_id": "@11-50",
                    "checked": True,
                    **say("Team size is 11 to 50."),
                },
            },
            {
                "tool": "select_option",
                "arguments": {
                    "element_id": "@country",
                    "option": "Canada",
                    **say("Country: Canada."),
                },
            },
            {
                "tool": "type_text",
                "arguments": {
                    "element_id": "@What would you like",
                    "text": "Piloting warehouse picking robots in our two depots.",
                    **say("Describing the use case."),
                },
            },
        ],
        [
            {
                "tool": "click",
                "arguments": {
                    "element_id": "@Review application",
                    **say("Heading to the review page."),
                },
            }
        ],
        [
            {
                "tool": "done",
                "arguments": {
                    "success": True,
                    "summary": "All set! I researched Lumen Robotics (CEO Priya Raman, $40M Series B, new Rotterdam lab), "
                    "drafted a LinkedIn note in outreach.md, and filled the partner application up to the review page. "
                    "I didn't submit it, so give it a look and hit submit when you're happy.",
                    "data": {
                        "ceo": "Priya Raman",
                        "hq": "Austin, Texas",
                        "funding": "$40M Series B (March 2026)",
                    },
                },
            }
        ],
    ]
    return ScriptedProvider(
        steps,
        plan=[
            "Open Lumen Robotics' profile",
            "Collect key facts",
            "Draft the LinkedIn note",
            "Fill the partner application",
            "Stop at review and report back",
        ],
        model="scripted-demo",
    )
