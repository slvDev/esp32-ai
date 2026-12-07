#ifndef POCKET_FEED_SIGNING_KEY_H
#define POCKET_FEED_SIGNING_KEY_H

// Public verification key only. The signing key remains on BETMAN Core.
static const char POCKET_FEED_SIGNING_PUBLIC_KEY[] PROGMEM = R"PEM(-----BEGIN PUBLIC KEY-----
MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEn86Rrkh3DpNy9dgoEJyjvaXR/4lF
IJB3FKfJtLAfQGa+MoXfPfPRj9Uq2e8z9ZlD1/q1XWonsqtQFGyDdGX8rA==
-----END PUBLIC KEY-----
)PEM";
static const char POCKET_FEED_SIGNING_KEY_ID[] = "p256-2026-01";

#endif
