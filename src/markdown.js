import DOMPurify from "dompurify";
import { marked } from "marked";

const markdownPolicy = {
  ALLOWED_TAGS: [
    "a", "blockquote", "br", "code", "del", "em", "h1", "h2", "h3", "h4",
    "h5", "h6", "hr", "li", "ol", "p", "pre", "strong", "table", "tbody",
    "td", "th", "thead", "tr", "ul",
  ],
  ALLOWED_ATTR: ["align", "class", "href", "start", "title"],
};

const citationSuffixes = /(?:\s+\[\d{1,2}\])+(?=\s*[.!?](?:\s|$)|\s*$)/g;

function stripTrailingCitationMarkers(root) {
  const blocks = root.querySelectorAll("p, li, td, th, h1, h2, h3, h4, h5, h6");

  for (const block of blocks) {
    const textNodes = [];
    const walker = document.createTreeWalker(block, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) {
      const node = walker.currentNode;
      if (block.tagName !== "LI" || node.parentElement?.closest("li") === block) {
        textNodes.push(node);
      }
    }

    const text = textNodes.map((node) => node.textContent).join("");
    const matches = [...text.matchAll(citationSuffixes)].reverse();
    if (!matches.length) continue;

    const offsets = [];
    let offset = 0;
    for (const node of textNodes) {
      offsets.push(offset);
      offset += node.textContent.length;
    }

    for (const match of matches) {
      const markerStart = match.index;
      const markerEnd = markerStart + match[0].length;

      for (let index = 0; index < textNodes.length; index += 1) {
        const node = textNodes[index];
        const nodeStart = offsets[index];
        const nodeEnd = nodeStart + node.textContent.length;
        const overlapStart = Math.max(markerStart, nodeStart);
        const overlapEnd = Math.min(markerEnd, nodeEnd);
        if (overlapStart >= overlapEnd || node.parentElement?.closest("a, code, pre")) continue;

        const localStart = overlapStart - nodeStart;
        const localEnd = overlapEnd - nodeStart;
        node.textContent = node.textContent.slice(0, localStart) + node.textContent.slice(localEnd);
      }
    }
  }
}

export function renderMarkdown(content) {
  const html = marked.parse(String(content ?? ""), { gfm: true });
  const container = document.createElement("div");
  container.innerHTML = DOMPurify.sanitize(html, markdownPolicy);
  stripTrailingCitationMarkers(container);
  return container.innerHTML;
}

export function revealAnswerWords(container) {
  const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT);
  const textNodes = [];
  while (walker.nextNode()) textNodes.push(walker.currentNode);

  const words = [];
  for (const textNode of textNodes) {
    const fragment = document.createDocumentFragment();
    const parts = textNode.textContent.match(/\s+|[^\s]+/g) || [];

    for (const part of parts) {
      if (/^\s+$/.test(part)) {
        fragment.append(document.createTextNode(part));
        continue;
      }

      const word = document.createElement("span");
      word.className = "answer-word";
      word.textContent = part;
      fragment.append(word);
      words.push(word);
    }

    textNode.replaceWith(fragment);
  }

  return words;
}
