# Victim and Rescuer plan (on hold)

Keep these roles separate from Disaster Assessment Studio. Revisit their design when the new plan is available.

- Goalpara-only exercise in two browser tabs. Use the teammate's Goalpara GIS data once its routable graph and mapped hospitals are verified. The existing prototype uses cached Goalpara OSM roads and historical assessment overlays.
- Shared SQLite state served by one backend. Victims can submit a road report. Rescuers confirm, dismiss or reopen it. Pending reports stay visible. Confirmed closures update both maps and affect routing.
- Victims can request a route to the nearest reachable hospital, or send an SOS and view its status. Rescuers receive and accept SOS requests, route to the victim, and route from the victim to a reachable hospital. Exclude modeled restrictions and confirmed closures from exercise routing.
- Preserve the victim first-aid guide for bleeding, burns, fractures, choking and unresponsiveness. Demo SOS is local. The prototype uses a labeled simulated handoff until a verified hospital can be connected.
- Show saved damage, severity and estimated debris layers. The saved assessment omitted population counts. Keep any future assumptions labeled in the UI.
- Paused Flutter code is in `lib/paused_response.dart`. The backend prototype is retained. The Studio exposes no role links, including via the old role URLs.
