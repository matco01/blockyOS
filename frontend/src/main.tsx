import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
// Fonts are bundled with the app (no requests to Google or anyone else).
import "@fontsource-variable/inter";
import App from "./App";
import "./styles.css";
import "./lab.css";
import "./dash.css";
import "./arena.css";
import "./tests.css";
import "./tools.css";
import "./experiments.css";
import "./flow.css";
import "./projects.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
