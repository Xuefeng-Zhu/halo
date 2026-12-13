"""Scrape a handful of real public API docs with Firecrawl to ground the OOD tool schemas (param names/enums)."""
import json, os, sys, urllib.request
URLS = {
    "spotify_start_playback": "https://developer.spotify.com/documentation/web-api/reference/start-a-users-playback",
    "homeassistant_climate": "https://www.home-assistant.io/integrations/climate/",
    "google_routes_compute": "https://developers.google.com/maps/documentation/routes/compute_route_directions",
    "todoist_rest": "https://developer.todoist.com/rest/v2/",
    "doordash_drive_quickstart": "https://developer.doordash.com/en-US/docs/drive/tutorials/get_started/",
    "deepl_translate": "https://developers.deepl.com/api-reference/translate",
}
os.makedirs("firecrawl_raw", exist_ok=True)
n = 0
for k, u in URLS.items():
    req = urllib.request.Request("https://api.firecrawl.dev/v1/scrape", method="POST",
        data=json.dumps({"url": u, "formats": ["markdown"], "onlyMainContent": True}).encode(),
        headers={"Authorization": "Bearer " + os.environ["FIRECRAWL_API_KEY"], "Content-Type": "application/json"})
    try:
        d = json.load(urllib.request.urlopen(req, timeout=120)); n += 1
        md = (d.get("data") or {}).get("markdown", "")
        open(f"firecrawl_raw/{k}.md", "w").write(md)
        print(k, len(md))
    except Exception as e:
        print(k, "ERR", e)
print("scrapes:", n)
