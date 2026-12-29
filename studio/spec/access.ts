import type { Page } from "@playwright/test";
import axe from "axe-core";
/** Load the audit into the test tab only. No dependencies ship in the viewer. */
export async function accessChecks(page: Page) {
  await page.evaluate(axe.source);
  return () =>
    page.evaluate(async () => {
      const result = await (window as Window & typeof globalThis & { axe: typeof axe }).axe.run(
        document,
        {
          runOnly: { type: "tag", values: ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"] },
          resultTypes: ["violations"],
        },
      );
      return result.violations.map((v) => ({
        rule: v.id,
        nodes: v.nodes.slice(0, 4).map((n) => [n.target.join(" "), n.failureSummary]),
      }));
    });
}
