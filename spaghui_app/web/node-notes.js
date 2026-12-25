"use strict";

function renderNotePreview(panel, node, text = node.params.note) {
  panel.replaceChildren();
  panel.hidden = node.params.markdown !== true || typeof text !== "string" || !text;
  if (panel.hidden) return;
  let list = null;
  for (const line of text.split("\n")) {
    const heading = /^(#{1,4})\s+(.+)/.exec(line);
    const item = /^[-*]\s+(.+)/.exec(line);
    let row;
    if (item) {
      if (!list) {
        list = element("ul");
        panel.append(list);
      }
      row = element("li");
      list.append(row);
    } else {
      list = null;
      if (!line.trim()) continue;
      row = element(heading ? "h" + Math.min(6, 2 + heading[1].length) : "p");
      panel.append(row);
    }
    const content = heading?.[2] ?? item?.[1] ?? line;
    for (const part of content.split(/(\*\*[^*]+\*\*|`[^`]+`)/)) {
      if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
        row.append(element("strong", "", part.slice(2, -2)));
      } else if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
        row.append(element("code", "", part.slice(1, -1)));
      } else row.append(document.createTextNode(part));
    }
  }
}
