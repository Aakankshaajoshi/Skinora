/** A calendar file with one weekly check-in at this time of day, for eight weeks. */
export function reminder(from = new Date()) {
  const p = (n) => String(n).padStart(2, "0");
  const f = (d) => `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}T${p(d.getHours())}${p(d.getMinutes())}00`;
  const a = new Date(from); a.setDate(a.getDate() + 7);
  const b = new Date(+a + 10 * 60e3);
  const utc = new Date().toISOString().replace(/[-:]|\.\d+/g, "");
  const text = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//SKINORA//Check-in//EN", "BEGIN:VEVENT", "UID:" + crypto.getRandomValues(new Uint32Array(2)).join("") + "@skinora", "DTSTAMP:" + utc, "DTSTART:" + f(a), "DTEND:" + f(b), "RRULE:FREQ=WEEKLY;COUNT=8", "SUMMARY:SKINORA skin check-in", "DESCRIPTION:Same place\\, same light\\, same distance.", "BEGIN:VALARM", "ACTION:DISPLAY", "DESCRIPTION:SKINORA skin check-in", "TRIGGER:PT0M", "END:VALARM", "END:VEVENT", "END:VCALENDAR", ""].join("\r\n");
  return new Blob([text], { type: "text/calendar" });
}
