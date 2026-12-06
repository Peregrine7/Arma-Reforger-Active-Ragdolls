# Known bugs

## Open

- **Friction too high in game (our solver).** Friction is 0.6 (Test Director slider, 0.3–1.2), but bodies still stop dead on the ground. Suspected cause: the friction itself works, but the contact solves as if the collider is inside the ground, so the body is held instead of sliding. Not being fixed yet. (Reported 2026-12-07.)
