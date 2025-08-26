# API

## `GET /`
Renders a simple HTML form.

## `GET /recommend?user_id=<id>&k=<int>`
Returns a table of top-N items using MF with popularity fallback.