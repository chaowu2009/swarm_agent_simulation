"""The tool layer: what a vehicle publishes that its LLM can call.

Each entry has a name, a description and a JSON schema, the same shape an MCP tool server lists.
"info" tools answer at once and the LLM keeps its turn. "act" tools start something and end the turn.
"""
WHY = {"reason": {"type": "string"}}
NUM, STR = {"type": "number"}, {"type": "string"}
SECTION = {"type": "integer"}

# Every word here is read by the model, so descriptions are kept short.
TOOLS = [
    ("accept_mission", "info", "Only for an order to survey or search: record it for the whole team and start on my_section. If it names no sections, give all six. stop_condition: only if the order says when to stop or come back early, those words. Otherwise an empty text; something to report is not one.",
     {"sections": {"type": "array", "items": SECTION}, "my_section": SECTION, "stop_condition": STR}),
    ("survey_section", "act", "Photograph all uncovered area in one section. Pick a free one.", {"section": SECTION}),
    ("continue_current", "act", "Keep doing what you are doing.", {}),
    ("send_message", "act", "Radio message. to: team, operator or a robot.", {"to": STR, "text": STR}),
    ("request_image", "act", "Ask a stuck teammate for an image of what holds it, before deciding to help.", {"robot": STR}),
    ("share_image", "act", "Send what YOUR camera sees. If you are stuck, it shows what holds you. to: team, operator or a robot.", {"to": STR}),
    ("clear_obstruction", "act", "Go to a stuck teammate and move the object holding it, at most 250 g.", {"robot": STR}),
    ("movement_test", "act", "Only if you are stuck: test whether you can move, after the object was moved.", {}),
    ("check_camera", "info", "Compare your images with your route to find when the camera failed.", {}),
    ("withdraw_coverage", "info", "After your camera failed: take back coverage that has no fresh image.", {}),
    ("go_look", "act", "Drive to a position, look around and report robots, debris and structures. Use to search or inspect.", {"x": NUM, "y": NUM}),
    ("drive_to", "act", "Drive to a position. Does not survey.", {"x": NUM, "y": NUM}),
    ("drive_relative", "act", "Drive relative to your heading. Negative left_m means right.", {"forward_m": NUM, "left_m": NUM}),
    ("follow", "act", "Follow a teammate that leads you. Needs no camera.", {"robot": STR}),
    ("lead_to_bay", "act", "Lead a teammate that cannot navigate to the bay.", {"robot": STR}),
    ("return_to_bay", "act", "Go to the bay, when the operator calls you back or no work is left for you.", {}),
    ("wait", "act", "Stay and wait, for example for a reply.", {"seconds": NUM}),
]
KIND = {name: kind for name, kind, _, _ in TOOLS}
PARAMS = {name: props for name, _, _, props in TOOLS}


def schemas():
    return [{"type": "function", "function": {
        "name": n, "description": d,
        "parameters": {"type": "object", "properties": {**WHY, **p}, "required": ["reason", *p]}}} for n, _, d, p in TOOLS]
