// npm install --prefix /tmp/lishu-browser playwright
// PLAYWRIGHT_BROWSERS_PATH=/tmp/lishu-playwright node /tmp/lishu-browser/node_modules/playwright/cli.js install chromium
// NODE_PATH=/tmp/lishu-browser/node_modules PLAYWRIGHT_BROWSERS_PATH=/tmp/lishu-playwright node tests/browser_smoke.cjs [image]
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");

(async () => {
  const frontend = path.resolve(__dirname, "../frontend");
  const imagePath = process.argv[2]
    ? path.resolve(process.argv[2])
    : path.resolve(__dirname, "../../Sources/lishu_full_dataset/images/laizihou_keshi_p011_001.png");
  const webUrl = process.env.LISHU_WEB_URL || "http://localhost:8080/";
  const apiUrl = process.env.LISHU_API_URL || "http://localhost:8000/recognize";
  const browser = await chromium.launch({ headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1365, height: 1000 } });
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.goto(webUrl);
    assert.equal(await page.locator("html").getAttribute("lang"), "en");
    assert.equal(await page.title(), "Lishu Recognition");
    assert.doesNotMatch(await page.locator("body").innerText(), /\p{Script=Han}/u);
    assert.equal(await page.locator("#workspace").isVisible(), false);
    const example = JSON.parse(fs.readFileSync(path.join(frontend, "assets/example.json"), "utf8"));
    const recognitionRequests = [];
    page.on("request", request => {
      if (request.url() === apiUrl && request.method() === "POST") recognitionRequests.push(request);
    });

    // A missing static example must leave uploads usable.
    await page.route("**/assets/example.json", route => route.fulfill({ status: 404, body: "Missing" }));
    await page.locator("#example-button").click();
    await page.waitForFunction(() => document.querySelector("#status").textContent.includes("Unable to load"));
    assert.equal(await page.locator("#example-button").isEnabled(), true);
    assert.equal(await page.locator("#workspace").isVisible(), false);
    await page.unroute("**/assets/example.json");

    await page.locator("#example-button").click();
    await page.waitForFunction(() => document.querySelector("#status").textContent === "Example result");
    await page.waitForFunction(count => document.querySelectorAll("#overlay rect").length === count, example.num_boxes);
    assert.equal(await page.locator(".character-row").count(), example.num_boxes);
    assert.equal(await page.locator("#recognized-text").textContent(), example.recognized_text);
    assert.equal(await page.locator("#recognize-button").isEnabled(), true);
    assert.equal(recognitionRequests.length, 0);

    // A user upload takes precedence over a delayed example response.
    let releaseExample;
    let exampleRequested;
    const exampleGate = new Promise(resolve => { releaseExample = resolve; });
    const exampleStarted = new Promise(resolve => { exampleRequested = resolve; });
    await page.route("**/assets/example.json", async route => {
      exampleRequested();
      await exampleGate;
      await route.fulfill({ json: example }).catch(() => {});
    });
    await page.locator("#example-button").click();
    await exampleStarted;
    await page.locator("#image-input").setInputFiles(imagePath);
    releaseExample();
    await page.waitForLoadState("networkidle");
    assert.equal(await page.locator("#status").textContent(), "");
    assert.equal(await page.locator("#overlay rect").count(), 0);
    assert.equal(await page.locator(".character-row").count(), 0);
    assert.equal(await page.locator("#example-button").isEnabled(), true);
    await page.unroute("**/assets/example.json");

    await page.locator("#image-input").setInputFiles(imagePath);
    await page.locator("#preview").waitFor({ state: "visible" });
    const started = Date.now();
    const responsePromise = page.waitForResponse(response => response.url() === apiUrl, { timeout: 120000 });
    await page.locator("#recognize-button").click();
    const response = await responsePromise;
    assert.equal(response.status(), 200);
    const result = await response.json();
    await page.waitForFunction(() => document.querySelector("#status").textContent === "Recognition complete");
    assert.equal(await page.locator("#overlay rect").count(), result.num_boxes);
    assert.equal(await page.locator(".character-row").count(), result.num_boxes);
    assert.equal(await page.locator("#recognized-text").textContent(), result.recognized_text || "No text detected");
    await page.setViewportSize({ width: 390, height: 844 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), true);
    const realElapsed = Date.now() - started;

    // Replacing a completed image must clear results even when the window resizes.
    await page.locator("#image-input").setInputFiles({ name: "replacement.png", mimeType: "image/png", buffer: fs.readFileSync(imagePath) });
    await page.setViewportSize({ width: 1365, height: 1000 });
    assert.equal(await page.locator("#overlay rect").count(), 0);
    assert.equal(await page.locator(".character-row").count(), 0);
    await page.route(apiUrl, route => route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "服务正在识别其他图片，请稍后重试" }) }));
    await page.locator("#recognize-button").click();
    await page.waitForFunction(() => document.querySelector("#status").textContent.includes("busy"));
    assert.doesNotMatch(await page.locator("#status").textContent(), /\p{Script=Han}/u);
    await page.locator("#image-input").setInputFiles({ name: "huge.png", mimeType: "image/png", buffer: Buffer.alloc(11 * 1024 * 1024) });
    assert.match(await page.locator("#status").textContent(), /10 MiB/);
    assert.deepEqual(errors, []);

    // Simulate the public host without publishing or contacting either real domain.
    const production = await browser.newPage();
    const csp = fs.readFileSync(path.join(frontend, "_headers"), "utf8").split("\n").find(line => line.includes("Content-Security-Policy:")).split("Content-Security-Policy: ")[1];
    await production.route("https://lishu.pinkhc.blog/**", route => {
      const pathname = new URL(route.request().url()).pathname;
      const name = pathname === "/" ? "index.html" : pathname.slice(1);
      const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css" };
      return route.fulfill({ path: path.join(frontend, name), contentType: types[path.extname(name)], headers: { "Content-Security-Policy": csp } });
    });
    await production.route("https://lishu-api.pinkhc.blog/recognize", route => route.fulfill({
      status: 200, contentType: "application/json", headers: { "Access-Control-Allow-Origin": "https://lishu.pinkhc.blog" }, body: JSON.stringify(result),
    }));
    production.on("pageerror", error => errors.push(error.message));
    await production.goto("https://lishu.pinkhc.blog/");
    await production.locator("#image-input").setInputFiles(imagePath);
    await production.locator("#recognize-button").click();
    await production.waitForFunction(() => document.querySelector("#status").textContent === "Recognition complete");
    assert.equal(await production.locator("#overlay rect").count(), result.num_boxes);
    assert.deepEqual(errors, []);
    const report = { webUrl, apiUrl, image: path.basename(imagePath), width: result.image_width, height: result.image_height, boxes: result.num_boxes, browserRoundTripMs: realElapsed, checks: ["static_example_without_api", "example_error_recovery", "upload_cancels_pending_example", "real_upload", "overlay_and_candidates", "mobile_layout", "reset_on_new_image", "busy_message", "upload_size_limit", "public_api_selection_with_csp_simulated"] };
    console.log(JSON.stringify(report, null, 2));
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
