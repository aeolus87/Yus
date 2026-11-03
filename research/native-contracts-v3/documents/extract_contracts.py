"""Render pinned filesystem contracts without importing upstream code."""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).parent
SOURCE = "src/filesystem/index.ts"
REVISION = "e6933ca98bea8120f44c144834cf32164c0ff62e"
TOOL_FACTS = {
    "read_text_file": "UTF-8 decoding. Nonzero head and tail cannot be combined. Zero is treated as omitted.",
    "read_multiple_files": "UTF-8 decoding. A singleton array is accepted. Results join path-prefixed text or per-path errors in input order.",
    "list_directory": "Lists immediate entries in native directory iteration order.",
    "list_directory_with_sizes": "Lists immediate entries. Name order uses localeCompare. Size order is descending. File sizes are formatted and combined size excludes directories.",
    "get_file_info": "Returns size, birth time, modification time, access time, file/directory flags and three octal permission digits from fs.stat.",
    "write_file": "Writes UTF-8 and returns a status message.",
    "edit_file": "Reads UTF-8 and normalizes line endings. Edits apply sequentially to the first match, with a whitespace-tolerant fallback. Dry run returns the diff without writing.",
    "create_directory": "Creates directories recursively and returns a status message.",
}

source = (ROOT / "sources" / SOURCE).read_text()
records = []
for name, facts in TOOL_FACTS.items():
    registration = re.search(r'server\.registerTool\(\s*"' + name + r'",\s*\{(?P<config>.*?)\n  \},', source, re.S)
    config = registration["config"]
    description_expression = re.search(r"description:\s*(.*?)\s*,\s*inputSchema:", config, re.S)[1]
    description = "".join(json.loads(value) for value in re.findall(r'"(?:[^"\\]|\\.)*"', description_expression))
    input_schema = re.search(r"inputSchema:\s*(.*?)\s*,\s*outputSchema:", config, re.S)[1]
    output_schema = re.search(r"outputSchema:\s*(.*?)\s*,\s*annotations:", config, re.S)[1]
    annotations = config.split("annotations:", 1)[1].strip().rstrip(",")
    text = "\n".join([
        name,
        description,
        "Inputs: " + " ".join(input_schema.split()),
        "Output: " + output_schema,
        "Annotations: " + annotations,
        facts,
    ])
    records.append({
        "id": name,
        "text": text,
        "native_description": description,
        "input_schema_source": input_schema,
        "output_schema_source": output_schema,
        "source": SOURCE,
        "source_line": source[:registration.start()].count("\n") + 1,
        "revision": REVISION,
        "helper_evidence": "src/filesystem/lib.ts",
    })
(ROOT / "contracts.json").write_text(json.dumps(records, indent=2) + "\n")
