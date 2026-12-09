// Latitude and month from a JPEG's EXIF data, when the camera saved them (app/app.py: exif_hints).
// Reads only what it needs: the date taken (DateTimeOriginal, else DateTime) and the GPS latitude.

export function exifHints(buffer) {
  const none = { lat: null, month: null };
  try {
    const v = new DataView(buffer);
    if (v.getUint16(0) !== 0xffd8) return none;  // not a JPEG
    let off = 2;
    while (off + 4 < v.byteLength) {
      const marker = v.getUint16(off), size = v.getUint16(off + 2);
      if (marker === 0xffe1 && v.getUint32(off + 4) === 0x45786966) return readTiff(v, off + 10);  // "Exif"
      if ((marker & 0xff00) !== 0xff00 || marker === 0xffda) break;  // start of image data: no EXIF
      off += 2 + size;
    }
  } catch { /* a damaged header just means no hints */ }
  return none;
}

function readTiff(v, start) {
  const little = v.getUint16(start) === 0x4949;
  const u16 = (o) => v.getUint16(start + o, little), u32 = (o) => v.getUint32(start + o, little);
  const ifd = (o) => {
    const tags = {};
    for (let i = 0, n = u16(o); i < n; i++) {
      const e = o + 2 + i * 12;
      tags[u16(e)] = { type: u16(e + 2), count: u32(e + 4), at: e + 8 };
    }
    return tags;
  };
  const ascii = (t) => {
    const at = t.count > 4 ? u32(t.at) : t.at;
    let s = "";
    for (let i = 0; i < t.count - 1; i++) s += String.fromCharCode(v.getUint8(start + at + i));
    return s;
  };
  const rationals = (t) => {
    const at = u32(t.at), out = [];
    for (let i = 0; i < t.count; i++) out.push(u32(at + 8 * i) / u32(at + 8 * i + 4));
    return out;
  };

  const ifd0 = ifd(u32(4));
  let taken = ifd0[0x8769] ? ifd(u32(ifd0[0x8769].at))[0x9003] : null;  // Exif IFD: DateTimeOriginal
  taken = taken || ifd0[0x0132];                                        // DateTime
  let month = null, lat = null;
  if (taken) {
    const m = /^\d{4}:(\d{2}):\d{2}/.exec(ascii(taken));
    if (m && +m[1] >= 1 && +m[1] <= 12) month = +m[1];
  }
  if (ifd0[0x8825]) {
    const gps = ifd(u32(ifd0[0x8825].at));
    if (gps[2]) {
      const [d, mi, s] = rationals(gps[2]);
      lat = (d + mi / 60 + s / 3600) * (gps[1] && ascii(gps[1]) === "S" ? -1 : 1);
      if (!Number.isFinite(lat)) lat = null;
    }
  }
  return { lat, month };
}
