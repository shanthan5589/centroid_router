# centroid_router

Production files layout. 

```text
centroid_router/
├── artifacts/
│   └── flagship_k32.npz
├── frontend/
│   ├── public/
│   │   └── favicon.svg
│   ├── src/
│   │   ├── components/
│   │   │   ├── assistant-ui/
│   │   │   │   ├── markdown-text.tsx
│   │   │   │   ├── thread-list.tsx
│   │   │   │   └── tooltip-icon-button.tsx
│   │   │   ├── icons/
│   │   │   │   └── centroid-mark.tsx
│   │   │   ├── ui/
│   │   │   │   ├── button.tsx
│   │   │   │   ├── dropdown-menu.tsx
│   │   │   │   ├── sheet.tsx
│   │   │   │   └── tooltip.tsx
│   │   │   ├── clone-thread-shell.tsx
│   │   │   └── grok-chat.tsx
│   │   ├── hooks/
│   │   │   └── use-attachment-src.ts
│   │   ├── lib/
│   │   │   ├── centroid-adapter.ts
│   │   │   ├── routing-store.ts
│   │   │   └── utils.ts
│   │   ├── App.tsx
│   │   ├── index.css
│   │   ├── main.tsx
│   │   └── vite-env.d.ts
│   ├── index.html
│   ├── package-lock.json
│   ├── package.json
│   ├── tsconfig.json
│   └── vite.config.ts
├── .env.example
├── README.md
├── __init__.py
├── app.py
├── config.py
├── inference.py
├── llm_client.py
├── models_registry.yaml
└── requirements.txt
```