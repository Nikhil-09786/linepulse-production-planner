# Google Sheets version: material shortage detector

A lightweight Google Apps Script version of the LinePulse MRP shortage check, for teams that plan in
Google Sheets. It explodes the MPS through the BOM, projects on-hand stock day by day, flags each part
RED / AMBER / GREEN, and can e-mail the alerts every morning.

## Setup (5 minutes)

1. Create a new Google Sheet.
2. Import each CSV from [`templates/`](templates) as its own tab with the same name
   (*File → Import → Upload → Insert new sheet*): `Inventory`, `BOM`, `MPS`, `OpenPOs`, `Settings`.
3. Open *Extensions → Apps Script*, paste [`ShortageDetector.gs`](ShortageDetector.gs) and save.
4. Reload the sheet. A **LinePulse** menu appears:
   - **Run shortage check**: writes a `Shortages` tab (colour-coded status and action) and a `Projection` tab
     (projected on-hand per part per day, with negative cells highlighted).
   - **Run check + e-mail alert**: also e-mails RED/AMBER parts to `alert_email` from `Settings`.
   - **Install daily 6 AM check**: time-driven trigger that runs the check and e-mails alerts every morning.

The template data comes from the simulated plant (`python -m src.export_sheets` regenerates it).
`Settings → today` fixes the planning date for the demo. Delete that row to plan from the real current date.

## Status rules

| Status | Rule | Action |
|---|---|---|
| RED | projected stock < 0 within the part's lead time | expedite: a normal order cannot arrive in time |
| AMBER | stock-out later in the horizon, or below safety stock within lead time | release a PO now (rounded to order qty) |
| GREEN | covered | none |

The core logic (`computeShortages`) is a pure function with no Sheets calls, so it is unit-tested in
Node: `node --test tests/apps_script.test.js`.
