import { renderPrompt } from "./prompt-editor.js";

export const replaceFields = true;
export function render(panel, context) {
    renderPrompt(panel, context);
}
