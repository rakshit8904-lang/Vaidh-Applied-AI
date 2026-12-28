from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    b = p.chromium.launch(executable_path=__import__("os").getenv("CHROMIUM"))
    t = b.new_page()
    t.goto("http://127.0.0.1:5050/")

    def click(x):
        t.get_by_text(x, exact=True).first.click()

    def has(x):
        t.get_by_text(x, exact=False).first.wait_for(timeout=4000)

    click("Use correction")
    has("30 March 2026")
    click("Research")
    for case in ("Q01", "Q09", "Q10"):
        t.select_option("select", case)
        click("Search")
        has("Potential support" if case == "Q10" else "With section links")
        print(case, t.locator("h3+p").first.inner_text()[:120])
    click("Client B")
    has("INR 160,000")
    assert "A-CEDAR" not in t.locator("body").inner_text()
    click("Documents")
    click("Try broken PDF")
    has("FileDataError")
    click("Experiments")
    has("MRR@5")
    print("Chromium passed: correction, graph, petition, switch, failure, results")
    b.close()
