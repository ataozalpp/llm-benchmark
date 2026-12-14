/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Absolute API origin (e.g. http://127.0.0.1:8000). Unset: same origin via the dev proxy. */
  readonly VITE_API_BASE?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
