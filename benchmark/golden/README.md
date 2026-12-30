# Golden outputs

What each model wrote, greedily, for four fixed prompts: a short answer, code,
step-by-step arithmetic, and a summary of a document of about 8,000 tokens.
`tools/golden-baseline.sh --check <target>` runs them again and compares byte for
byte.

- One folder per Mac model (`sysctl -n hw.model`), because the last bit of a sum
  can differ between GPU generations. `Mac16,12` is the 16 GB MacBook Air M4 this
  project is developed on. `Mac15,3` is the earlier M3 reference capture.
- The header of each file says what was run and at which commit it was captured.
- `prompts/long-document.txt` is model input. Changing a byte of it invalidates
  every `-longdoc` file, so do not correct or update it.
- `qwen3.8-flash-next-…-longdoc.txt` has no text under its header on purpose. On
  that prompt the model ends its turn after one token, and the file pins that.
- Three Inkling 2 Mini builds share one install folder name. Check the target that
  matches the installed build: `inkling-nvfp4`, `inkling-mixed` or `inkling-4`.

A mismatch means the output changed. Find out why; never capture again to make it
go away.
