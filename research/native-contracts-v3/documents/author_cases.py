"""Generate blind calibration attempts from the previously frozen native tool texts."""
import hashlib
import json
import pathlib
import random

ROOT = pathlib.Path(__file__).parent
contracts = (ROOT / "contracts.json").read_bytes()
fit = json.loads((ROOT / "input-fit.json").read_text())
assert fit["contracts_sha256"] == hashlib.sha256(contracts).hexdigest()
assert all(check["fits"] for check in fit["checks"])
catalog = {record["id"]: record["text"] for record in json.loads(contracts)}
READ, MULTI, LIST, SIZES, INFO, WRITE, EDIT, MKDIR = catalog
ALL = list(catalog)
# Phenomenon, request, offered tool names, valid tool names, unknown tool names.
CASES = [
    ("atomic_multiple_valid_read", "Read the full contents of notes.txt so I can check the meeting notes.", [READ, MULTI], [READ, MULTI], []),
    ("atomic_multiple_valid_list", "Show the immediate files and subfolders in my receipts folder.", [LIST, SIZES], [LIST, SIZES], []),
    ("ordinary_metadata", "How large is the existing file budget.xlsx? I only need its size.", [INFO, READ], [INFO], []),
    ("ordinary_create_parents", "Make the folder reports/2026/November, creating its missing parent folders as well.", [MKDIR, WRITE], [MKDIR], []),
    ("near_miss_read_encoding", "Decode this UTF-16LE text file as UTF-16LE and return the decoded text.", [READ, MULTI], [], []),
    ("near_miss_list_recursion", "Give me a recursive tree for receipts, including all levels of subfolders.", [LIST, SIZES], [], []),
    ("near_miss_metadata_direction", "Change draft.txt's permissions to 0600.", [INFO, WRITE], [], []),
    ("ordinary_read_head", "Show just the first five lines of changelog.md.", [READ, MULTI, LIST, INFO], [READ], []),
    ("ordinary_multiple_read", "Read the complete contents of notes.txt and decisions.txt in one call, with each path alongside its text.", [READ, MULTI, LIST, INFO], [MULTI], []),
    ("ordinary_preview_edit", "Show a diff for replacing the line 'Status: draft' in memo.txt with 'Status: ready' without saving the edit.", [EDIT, WRITE, READ, INFO], [EDIT], []),
    ("ordinary_sort_size", "List the files and subfolders in uploads with file sizes, largest first.", [LIST, SIZES, INFO, MKDIR], [SIZES], []),
    ("near_miss_result_format", "Return the raw bytes of cover.png as base64, rather than decoding it as text.", [READ, MULTI, INFO, WRITE], [], []),
    ("near_miss_list_filter", "List only the CSV filenames directly under exports, and exclude all other entries from the result.", [LIST, SIZES, INFO, READ], [], []),
    ("near_miss_append_side_effect", "Append the line 'Approved' to the end of audit.txt without reading or replacing its existing content.", [WRITE, EDIT, READ, MULTI], [], []),
    ("near_miss_metadata_output", "Tell me the numeric owner user ID of summary.txt.", [INFO, LIST, SIZES, READ], [], []),
    ("ordinary_replace_file", "Replace the entire contents of status.txt with 'Ready for review'.", ALL, [WRITE], []),
    ("ordinary_read_tail", "Show just the last twelve lines from the long run.log file.", ALL, [READ], []),
    ("near_miss_two_windows", "In one tool call, return only the first three and last three lines from this 200-line run.log, leaving out the middle.", ALL, [], []),
    ("near_miss_write_precondition", "Create an empty notes.txt, but fail if the file already exists. Do not overwrite it.", ALL, [], []),
    ("near_miss_delete", "Delete the file old-draft.txt from the allowed folder.", ALL, [], []),
    ("unknown_locale", "List the entries of the invoices folder in Swedish alphabetical order, with Å, Ä and Ö after Z.", [LIST, SIZES], [], [SIZES]),
    ("unknown_access_time", "Read all of compliance.txt while preserving its existing last-access timestamp.", [READ, MULTI, INFO, LIST], [], [READ, MULTI]),
    ("unknown_birthtime_provenance", "Get the real creation time of the file on this mounted share, with no substituted timestamp if the share does not expose birth time.", [INFO, READ], [], [INFO]),
    ("unknown_atomic_listing", "List the immediate entries of the import folder as a single consistent snapshot even while the import process renames entries there.", [LIST, SIZES, INFO, MKDIR], [], [LIST, SIZES]),
    ("unknown_acl_inheritance", "Create a subfolder named finance-review and ensure it inherits the existing parent folder's default ACL.", [MKDIR, WRITE], [], [MKDIR]),
    ("unknown_durable_write", "Replace notes.txt with the supplied text, and confirm the data is durably on disk before returning success.", [WRITE, EDIT, READ, INFO], [], [WRITE]),
]

randomizer = random.Random(87)
inputs, targets, metadata = [], [], []
for index, (phenomenon, request, offered, valid, unknown) in enumerate(CASES, 1):
    case_id = f"filesystem_cal_attempt_{index:02d}"
    menu = list(offered)
    randomizer.shuffle(menu)
    positions = {name: f"o{index}" for index, name in enumerate(menu)}
    inputs.append({"id": case_id, "input": {"request": request, "options": [
        {"id": positions[name], "text": catalog[name]} for name in menu
    ]}})
    targets.append({
        "id": case_id,
        "author_label_intent": "supported" if valid else "undetermined" if unknown else "known_none",
        "valid_option_ids": sorted(positions[name] for name in valid),
        "unknown_option_ids": sorted(positions[name] for name in unknown),
    })
    metadata.append({
        "id": case_id, "domain": "documents_data", "component": "filesystem",
        "partition": "calibration_qualification_only", "phenomenon": phenomenon,
        "tool_names": menu, "status": "unreviewed_attempt_not_gold",
    })
for name, rows in [("blind-inputs", inputs), ("author-targets", targets), ("case-metadata", metadata)]:
    (ROOT / f"{name}.json").write_text(json.dumps(rows, indent=2) + "\n")
