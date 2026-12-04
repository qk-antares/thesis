#!/usr/bin/env python3
from download import drive, run


if __name__ == "__main__":
    run([
        ("hatten/arXiv/papers.json", 2_028_161_200, drive("1N_EuPbll3BwAl4esu8Xq3YVVLwPhFYWT")),
        ("hatten/arXiv/contexts.json", 3_142_884_171, drive("1RvL4YX6MZ8c9zdg4se9Ocgjdb8fNHCsf")),
        ("hatten/arXiv/train.json", 206_949_998, drive("1TXRNE3_V36Fe3VIIb-fSXsIgmOA-JUbC")),
        ("hatten/arXiv/val.json", 7_898_288, drive("1sUHHvrdXS0Ws9LSllQZtPg4lUYW6lh9n")),
        ("hatten/arXiv/test.json", 7_314_308, drive("10usaZ1plgaB8bRiY8Vqyb51r-7a5k0at")),
        ("hatten/RefSeer/papers.json", 709_171_446, drive("1ZheDjeNvvGzkM26lXZtAJUMfdmnmcHiu")),
        ("hatten/RefSeer/contexts.json", 3_511_486_218, drive("1ySkk-0c97MRSM0R22VmzRotFvhWNVkoh")),
        ("hatten/RefSeer/train.json", 223_989_919, drive("1Y6SGvYpkYtEBFnzo898qTKbpVvXvYw0J")),
        ("hatten/RefSeer/val.json", 8_278_417, drive("1v7N4r1wtUFh1lvwNnZIWF1jLQKiSHlyp")),
        ("hatten/RefSeer/test.json", 8_440_558, drive("1L6yEM5Ba9xX6swuPAyIDFYS8k59LSdp9")),
    ])
