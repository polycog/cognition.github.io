// Runs WebLLM inference off the main thread (driven by llm.js).
// Part of the template: you shouldn't need to edit this file.
import { WebWorkerMLCEngineHandler } from "https://esm.run/@mlc-ai/web-llm@0.2.89";

const handler = new WebWorkerMLCEngineHandler();
self.onmessage = (msg) => handler.onmessage(msg);
