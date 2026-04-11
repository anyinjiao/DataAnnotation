// Minimal .npy reader for C-order int32/uint32/float32 (enough for labels)
export function parseNPY(arrayBuffer) {
  const u8 = new Uint8Array(arrayBuffer);

  // magic \x93NUMPY
  const magic = String.fromCharCode(...u8.slice(0, 6));
  if (magic !== "\x93NUMPY") throw new Error("Not a NPY file");

  const major = u8[6], minor = u8[7];
  let headerLen = 0;
  let offset = 8;

  if (major === 1) {
    headerLen = new DataView(arrayBuffer, offset, 2).getUint16(0, true);
    offset += 2;
  } else if (major === 2) {
    headerLen = new DataView(arrayBuffer, offset, 4).getUint32(0, true);
    offset += 4;
  } else {
    throw new Error(`Unsupported NPY version ${major}.${minor}`);
  }

  const headerText = new TextDecoder("latin1").decode(u8.slice(offset, offset + headerLen));
  offset += headerLen;

  // Parse header dict text
  const descrMatch = headerText.match(/'descr'\s*:\s*'([^']+)'/);
  const fortMatch  = headerText.match(/'fortran_order'\s*:\s*(True|False)/);
  const shapeMatch = headerText.match(/'shape'\s*:\s*\(([^)]+)\)/);

  if (!descrMatch || !fortMatch || !shapeMatch) {
    throw new Error("Failed to parse NPY header: " + headerText);
  }

  const descr = descrMatch[1];
  const fortran = (fortMatch[1] === "True");
  if (fortran) throw new Error("Fortran order not supported (need C-order)");

  const shape = shapeMatch[1]
    .split(",")
    .map(s => s.trim())
    .filter(s => s.length > 0)
    .map(s => parseInt(s, 10));

  const nElem = shape.reduce((a,b) => a*b, 1);

  let ArrayType = null;
  if (descr === "<i4" || descr === "|i4") ArrayType = Int32Array;
  else if (descr === "<u4" || descr === "|u4") ArrayType = Uint32Array;
  else if (descr === "<f4" || descr === "|f4") ArrayType = Float32Array;
  else throw new Error(`Unsupported dtype: ${descr}`);

  const data = new ArrayType(arrayBuffer, offset);
  if (data.length < nElem) throw new Error("NPY data truncated");

  return { shape, data: data.subarray(0, nElem), descr };
}
