const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'C:/Users/huuhu/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const fs = require('fs');
const path = require('path');
const root = __dirname;
const url = process.env.ATLAS_URL || 'http://127.0.0.1:8787';
const assert = (value, message) => {if (!value) throw Error(message);};

(async () => {
  const browser = await chromium.launch({channel: 'chrome', headless: true});
  try {
    const page = await browser.newPage({viewport: {width: 1480, height: 1080}, deviceScaleFactor: 1});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(url + '/index.html', {waitUntil: 'networkidle'});
    await page.screenshot({path: path.join(root, 'preview-desktop.png'), fullPage: true});
    assert(await page.locator('#count-gfs').innerText() === '616 ô / ngày', 'GFS coverage');
    await page.locator('#forest-search').fill('khong-co-khu-rung-nay-xyz');
    assert(await page.locator('.forest-result').count() === 0, 'Unknown forest must not receive an invented name');
    await page.locator('#forest-search').fill('');
    await page.selectOption('#forest-province', 'Tỉnh Ninh Bình');
    assert((await page.locator('#forest-results').innerText()).includes('Cúc Phương'), 'Forest province filter');
    await page.selectOption('#forest-province', '');
    await page.locator('#forest-search').fill('cuc phuong');
    assert(await page.locator('.forest-result').count() === 1, 'Accent-insensitive forest search');
    await page.locator('#forest-search').press('Enter');
    assert((await page.locator('#inspector').innerText()).includes('Cúc Phương'), 'Named forest selection');
    assert((await page.locator('#inspector').innerText()).includes('Tỉnh Ninh Bình'), 'Forest location details');
    assert(await page.evaluate(() => ATLAS_TEST.map.getZoom() > 7), 'Select forest zooms to real bounds');
    await page.locator('#layer-forests').uncheck();
    await page.locator('#layer-forests').check();
    const target = await page.evaluate(() => {
      const p = ATLAS_DATA.forests.features.find(f => f.properties.name === 'Cúc Phương').properties;
      const pixel = ATLAS_TEST.map.latLngToContainerPoint(p.label_point);
      const rect = document.getElementById('map').getBoundingClientRect();
      return {x: pixel.x + rect.left, y: pixel.y + rect.top, id: p.id, zoom: ATLAS_TEST.map.getZoom()};
    });
    await page.mouse.move(15,15);
    await page.mouse.move(target.x, target.y);
    await page.locator('.forest-tooltip').waitFor({state: 'visible'});
    assert((await page.locator('.forest-tooltip').innerText()).includes('Cúc Phương'), 'Real mouse hover shows forest name');
    assert(await page.locator(`[data-forest-id="${target.id}"]`).getAttribute('fill-opacity') === '0.35', 'Hover highlights polygon');
    assert(await page.evaluate(() => ATLAS_TEST.map.getZoom()) === target.zoom, 'Hover leaves camera steady');
    await page.mouse.move(15,15);
    assert(await page.locator(`[data-forest-id="${target.id}"]`).getAttribute('fill-opacity') === '0.06', 'Mouse out restores polygon');
    await page.mouse.click(target.x, target.y);
    assert(await page.evaluate(id => ATLAS_TEST.state.selected?.id === id, target.id), 'Actual polygon click pins forest');
    await page.mouse.move(target.x, target.y);
    await page.screenshot({path: path.join(root, 'preview-forest-focus.png'), fullPage: true});
    const combinedForest = await page.evaluate(() => ATLAS_DATA.forests.features.find(f => f.properties.id === 'odv-042').properties);
    await page.locator('#forest-search').fill(combinedForest.name);
    await page.locator(`[data-forest-result="${combinedForest.id}"]`).click();
    await page.locator('#all-fires').check();
    const screenPoint = latlng => page.evaluate(position => {
      const pixel = ATLAS_TEST.map.latLngToContainerPoint(position);
      const rect = document.getElementById('map').getBoundingClientRect();
      return {x: pixel.x + rect.left, y: pixel.y + rect.top};
    }, latlng);
    const observedPoints = {snpp: [12.52402,108.64314], noaa20: [12.52328,108.6554]};
    for(const sensor of ['snpp','noaa20']) {
      await page.locator('#layer-'+(sensor === 'snpp' ? 'noaa20' : 'snpp')).uncheck();
      await page.locator('#layer-'+sensor).check();
      await page.locator('#layer-forests').uncheck();
      await page.locator('#layer-forests').check();
      const forestPosition = await screenPoint(combinedForest.label_point);
      await page.mouse.move(15,15);
      await page.mouse.move(forestPosition.x, forestPosition.y);
      assert(await page.locator(`[data-forest-id="${combinedForest.id}"]`).getAttribute('fill-opacity') === '0.35', sensor + ' allows forest hover');
      await page.mouse.click(forestPosition.x, forestPosition.y);
      assert(await page.evaluate(id => ATLAS_TEST.state.selected?.id === id, combinedForest.id), sensor + ' allows forest click');
      assert(await page.locator('#layer-'+sensor).isChecked(), 'Forest selection preserves '+sensor);
      const pointPosition = await screenPoint(observedPoints[sensor]);
      await page.mouse.click(pointPosition.x, pointPosition.y);
      assert(await page.evaluate(name => ATLAS_TEST.state.selected?.type === name, sensor), 'Actual point click with forest visible: '+sensor);
      assert((await page.locator('#inspector').innerText()).includes('FRP'), 'Point details with forests: '+sensor);
      await page.mouse.move(forestPosition.x, forestPosition.y);
      assert(await page.evaluate(name => ATLAS_TEST.state.selected?.type === name, sensor), 'Forest hover preserves selected point: '+sensor);
      assert((await page.locator('#record-kind').innerText()).includes('VIIRS'), 'Hover keeps pinned point inspector');
      await page.mouse.click(forestPosition.x, forestPosition.y);
      assert(await page.evaluate(id => ATLAS_TEST.state.selected?.id === id, combinedForest.id), 'Switch from point back to forest: '+sensor);
      assert(await page.locator('#layer-'+sensor).isChecked(), 'Switching back keeps '+sensor+' visible');
      assert(await page.evaluate(name => ATLAS_TEST.map.hasLayer(ATLAS_TEST.layers[name]), sensor), 'Point layer remains on map: '+sensor);
    }
    await page.locator('#layer-snpp').check();
    await page.locator('#forest-mode').click();
    assert(await page.locator('#layer-snpp').isChecked() && await page.locator('#layer-noaa20').isChecked(), 'Explore forests preserves both point sources');
    await page.locator(`[data-forest-result="${combinedForest.id}"]`).click();
    assert(await page.locator('#layer-snpp').isChecked() && await page.locator('#layer-noaa20').isChecked(), 'Search selection preserves both point sources');
    await page.mouse.move(15,15);
    await page.screenshot({path: path.join(root, 'preview-forest-hotspots.png'), fullPage: true});
    for (const name of ['forests', 'gfs', 'snpp', 'noaa20', 'worldcover', 'boundary']) {
      await page.locator(`[data-solo="${name}"]`).click();
      assert(await page.locator('.dataset-list input:checked').count() === 1, 'Solo ' + name);
      assert(await page.evaluate(n => ATLAS_TEST.map.hasLayer(ATLAS_TEST.layers[n]), name), 'Map layer ' + name);
    }
    await page.locator('[data-solo="gfs"]').click();
    await page.evaluate(() => {ATLAS_TEST.layers.gfs.getLayers()[250].fire('click', {});});
    assert((await page.locator('#record-kind').innerText()).includes('GFS'), 'Grid inspector');
    for (const value of ['rh', 'wind', 'rain', 'temp']) await page.selectOption('#variable', value);
    await page.locator('#day-slider').fill('0');
    await page.locator('#day-slider').dispatchEvent('input');
    assert((await page.locator('#selected-date').innerText()).includes('20/10/2026'), 'Date selection');
    await page.locator('[data-solo="snpp"]').click();
    await page.locator('#all-fires').check();
    assert(await page.evaluate(() => ATLAS_TEST.layers.snpp.getLayers().length) === 1054, 'All S-NPP points');
    await page.evaluate(() => {ATLAS_TEST.layers.snpp.getLayers()[0].fire('click', {});});
    assert((await page.locator('#inspector').innerText()).includes('FRP'), 'Point inspector');
    await page.locator('[data-solo="noaa20"]').click();
    assert(await page.evaluate(() => ATLAS_TEST.layers.noaa20.getLayers().length) === 1050, 'All NOAA-20 points');
    await page.locator('[data-solo="worldcover"]').click();
    await page.waitForFunction(() => !!imageCanvas);
    const wc = await page.evaluate(() => {
      const c = imageCanvas;
      const pixels = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
      let k = 0;
      for (; k < pixels.length; k += 4) if (pixels[k + 3]) break;
      const n = k / 4, x = n % c.width, y = Math.floor(n / c.width);
      const [[south, west], [north, east]] = ATLAS_DATA.worldcover.bounds;
      inspectLand({lat: north - (y + .5) / c.height * (north - south), lng: west + (x + .5) / c.width * (east - west)});
      return document.getElementById('inspector').innerText;
    });
    assert(!wc.includes('Không có giá trị'), 'WorldCover pixel inspector');
    await page.locator('#reset').click();
    const secret = await page.request.get(url + '/.env');
    assert(secret.status() === 404, 'Secret file must be blocked');
    await page.setViewportSize({width: 390, height: 844});
    await page.waitForTimeout(250);
    await page.screenshot({path: path.join(root, 'preview-mobile.png'), fullPage: true});
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'Mobile horizontal overflow');
    const touch = await browser.newContext({viewport: {width: 390, height: 844}, isMobile: true, hasTouch: true});
    const touchPage = await touch.newPage();
    touchPage.on('pageerror', error => errors.push(error.message));
    await touchPage.goto(url + '/index.html', {waitUntil: 'networkidle'});
    await touchPage.locator('#forest-search').fill('cuc phuong');
    await touchPage.locator('.forest-result').tap();
    assert(await touchPage.evaluate(() => ATLAS_TEST.state.selected?.type === 'forests'), 'Touch selects named forest');
    assert((await touchPage.locator('.forest-tooltip').innerText()).includes('Cúc Phương'), 'Touch shows forest label');
    const mapPosition = await touchPage.locator('.map-area').boundingBox();
    assert(mapPosition.y >= 0 && mapPosition.y < 844, 'Mobile selection scrolls map into view');
    await touch.close();
    assert(errors.length === 0, 'Browser errors: ' + errors.join(';'));
    const report = {status: 'passed', solo_layers: 6, named_forest_areas: await page.evaluate(() => ATLAS_DATA.forests.features.length),
      forest_search_without_accents: true, forest_province_filter: true, forest_actual_mouse_hover_and_click: true,
      forest_hover_does_not_move_map: true, gfs_days: 10, gfs_variables: 4, snpp_points: 1054,
      point_and_forest_actual_mouse_selection: ['snpp','noaa20'], forest_selection_preserves_point_layers: true,
      noaa20_points: 1050, worldcover_pixel_lookup: true, secret_http_status: secret.status(),
      mobile_no_horizontal_overflow: true, mobile_touch_forest_selection: true, browser_errors: errors};
    fs.writeFileSync(path.join(root, 'verification-ui.json'), JSON.stringify(report, null, 2));
    console.log(JSON.stringify(report));
  } finally {
    await browser.close();
  }
})().catch(error => {console.error(error.stack); process.exitCode = 1;});
