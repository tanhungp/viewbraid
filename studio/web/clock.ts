/** Native reports use zero-based seconds and one-based 30 Hz source frames.
 * Keep sub-millisecond precision until presentation, including off-grid seeds.
 */
export const SOURCE_FPS = 30;

export const reportFrame = (second: number) => second * SOURCE_FPS + 1;
export const frameTime = (origin: number, frame: number) => origin + ((frame - 1) * 1000) / SOURCE_FPS;
export const nearestReport = (frame: number) => Math.round((frame - 1) / SOURCE_FPS);
export const reportSecond = (origin: number, time: number) => Math.floor((time - origin) / 1000);
export const sameInstant = (a: number, b: number) => Math.abs(a - b) < 0.001;
