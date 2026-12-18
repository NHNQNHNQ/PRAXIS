# Knowledge library

The bundled library focuses on how to report evidence, explain uncertainty and identify unsupported conclusions. It contains 52 domain records and [two shared rules](../knowledge/_common.json). The shared rules describe how to respond to missing inputs and how to distinguish illustrative values from tool output.

## Browse by question

| Domain | Question covered by its four records |
| --- | --- |
| [Cell biology](../knowledge/cell.json) | Do two counts cover the same image region? |
| [CRISPR](../knowledge/crispr.json) | Which source establishes the release used in an archived report? |
| [Cryo-EM](../knowledge/cryo.json) | Does a resolution estimate describe the whole map or a local region? |
| [Molecular docking](../knowledge/dock.json) | Is a ranking being confused with an independent validation result? |
| [Drug discovery](../knowledge/drug.json) | Can two records be matched when display names agree but identifiers differ? |
| [Enzymology](../knowledge/enzyme.json) | What does a numeric column in a structure file represent? |
| [Immunology](../knowledge/immuno.json) | Was the precision of the original label preserved? |
| [Molecular dynamics](../knowledge/md.json) | How much of a planned trajectory does the output actually cover? |
| [Microbiome](../knowledge/microbiome.json) | What does the denominator tell us about a change in relative abundance? |
| [Omics](../knowledge/omics.json) | Which observations and units support a reported summary? |
| [Pharmacology](../knowledge/pharma.json) | Are an estimate and its uncertainty reported together? |
| [Protein science](../knowledge/protein.json) | Is agreement across runs independent evidence? |
| [Synthetic biology](../knowledge/synth.json) | Can the same mean describe different distributions? |

## Where the records come from

The maintainers selected one reporting topic per domain from the PRAXIS knowledge library and rewrote the guidance as short, self-contained English records. Cases and counterexamples use illustrative scenarios to show how a rule changes a conclusion. They describe no individual user's project. The numbers are teaching examples. The Omics records also adapt the framework's numeric summary example.

Each topic includes a `case` describing a situation, a `negative` showing a plausible mistake, a `rule` giving a decision criterion and a `skill` describing an input and an expected output. Skills are text. In the bundled examples only the Omics summary has a corresponding Python handler.

## Read and adapt a record

A knowledge file contains a JSON object or an array of objects. The example below can be saved in a separate directory and loaded with `MemoryStore.from_directory`.

```json
{
  "id": "table-unit-check",
  "kind": "rule",
  "domain": "omics",
  "title": "Keep the measurement unit",
  "content": "When quoting a mean, retain the unit supplied with its measurements.",
  "tags": ["measurements", "units", "summary"]
}
```

Use a unique `id` across the directory. The five string fields are required. The optional `tags` field is an array of nonempty strings. Use `praxis domains` to list identifiers and reserve `_common` for shared rules. Every JSON file under the chosen directory is parsed, so keep configuration files elsewhere.

## Retrieval behavior

The runtime loads shared rules independently of search ranking. It searches the chosen domain for up to five hits. Matching terms in the title, tags and content contribute weights of 3, 2 and 1 respectively. Scores are divided by the number of distinct query terms, with record IDs breaking ties. A score describes lexical overlap and has no statistical confidence interpretation.

The tokenizer folds case, ignores common English function words and handles mixed text with overlapping two- and three-character groups for longer runs of CJK ideographs. The included content is English. Retrieval does not translate queries. A search with no matching domain records leaves a visible trace entry.

See [the Python API](API.md) to register tools separately or supply your own records.
