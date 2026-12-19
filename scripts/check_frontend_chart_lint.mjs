import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const require = createRequire(path.join(root, 'frontend', 'package.json'));
const ts = require('typescript');

function sourceFiles(directory) {
  const files = [];
  for (const entry of fs.readdirSync(directory, { withFileTypes: true })) {
    const full = path.join(directory, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === '__tests__') continue;
      files.push(...sourceFiles(full));
      continue;
    }
    if (!/\.(ts|tsx)$/.test(entry.name) || /\.(test|spec)\.(ts|tsx)$/.test(entry.name)) continue;
    files.push(full);
  }
  return files;
}

function propertyName(name) {
  if (ts.isIdentifier(name) || ts.isStringLiteral(name)) return name.text;
  return null;
}

function stringLiteralValue(node) {
  let current = node;
  while (
    ts.isAsExpression(current) ||
    ts.isParenthesizedExpression(current) ||
    (typeof ts.isSatisfiesExpression === 'function' && ts.isSatisfiesExpression(current))
  ) {
    current = current.expression;
  }
  return ts.isStringLiteral(current) || ts.isNoSubstitutionTemplateLiteral(current)
    ? current.text
    : null;
}

function isDataZoomConfig(node) {
  let current = node.parent;
  let checkedInlineObject = false;
  while (current) {
    if (ts.isPropertyAssignment(current) && propertyName(current.name) === 'dataZoom') {
      return true;
    }
    if (!checkedInlineObject && ts.isObjectLiteralExpression(current)) {
      checkedInlineObject = true;
      const hasZoomType = current.properties.some(
        (property) =>
          ts.isPropertyAssignment(property) &&
          propertyName(property.name) === 'type' &&
          ['inside', 'slider'].includes(stringLiteralValue(property.initializer)),
      );
      if (hasZoomType) return true;
    }
    current = current.parent;
  }
  return false;
}

function findViolations(file) {
  const source = fs.readFileSync(file, 'utf8');
  const sourceFile = ts.createSourceFile(
    file,
    source,
    ts.ScriptTarget.Latest,
    true,
    file.endsWith('.tsx') ? ts.ScriptKind.TSX : ts.ScriptKind.TS,
  );
  const violations = [];
  const visit = (node) => {
    if (
      ts.isPropertyAssignment(node) &&
      propertyName(node.name) === 'filterMode' &&
      stringLiteralValue(node.initializer) === 'none' &&
      isDataZoomConfig(node)
    ) {
      const position = sourceFile.getLineAndCharacterOfPosition(node.getStart(sourceFile));
      violations.push({
        file: path.relative(root, file),
        line: position.line + 1,
        column: position.character + 1,
      });
    }
    ts.forEachChild(node, visit);
  };
  visit(sourceFile);
  return violations;
}

const violations = sourceFiles(path.join(root, 'frontend', 'src')).flatMap(findViolations);
if (violations.length > 0) {
  for (const violation of violations) {
    console.error(
      `${violation.file}:${violation.line}:${violation.column} ` +
        "dataZoom filterMode 'none' disables visible-range filtering and breaks Y-axis scaling; " +
        'keep default filtering and densify line boundary data instead.',
    );
  }
  process.exit(1);
}
