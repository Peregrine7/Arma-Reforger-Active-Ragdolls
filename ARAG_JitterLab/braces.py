import sys
for p in sys.argv[1:]:
    s = open(p, encoding='utf-8').read()
    d = 0; bad = None; line = 1; i = 0; n = len(s)
    while i < n:
        ch = s[i]
        if ch == '\n':
            line += 1
        elif s.startswith('//', i):
            j = s.find('\n', i); i = n if j < 0 else j; continue
        elif ch == '"':
            i += 1
            while i < n and s[i] != '"':
                i += 2 if s[i] == '\\' else 1
        elif ch == '{':
            d += 1
        elif ch == '}':
            d -= 1
            if d < 0 and bad is None:
                bad = line
        i += 1
    print(p, 'depth', d, 'first negative at line', bad)
