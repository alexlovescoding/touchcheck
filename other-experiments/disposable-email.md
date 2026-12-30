# Do disposable-email blocklists block a domain's new, honest owner?

29 December 2026. Many sites refuse sign-ups from domains on public lists of disposable email providers. A domain can expire and be bought by someone ordinary. Does the list keep blocking them?

## Method
We took the .com and .net domains that were on the [disposable-email-domains](https://github.com/disposable-email-domains/disposable-email-domains) list in October 2018 and are still on it, and compared each registration date with the date it was listed. Then we looked at a random 50 of those registered later. Drop if under 3% were re-registered, or if under 20% of the sample (10 domains) were ordinary owners.

## Result
- The list is rarely pruned: 2,823 of the 2,954 domains listed in October 2018 (95.6%) are still there. That does not make the entries wrong.
- **588 of 1,323 (44%) have a registration date later than their listing.** This passed the first line.
- They are not all ordinary buyers. 121 share one mail server, and 120 of those were registered within two days in August 2023, which looks like one bulk buyer.
- **Of the 50 sampled, none was confirmed as an ordinary owner.** 12 belonged to that bulk group, 8 were inactive, 9 were for sale or parked, 2 led to adult sites, and 19 could not be judged.

The second line needed 10, so the question was dropped. The 19 unknowns mean this does not show that nobody is wrongly blocked, only that we could not find enough evidence.

## Limits
A domain transferred directly keeps its old registration date, so some new owners are missed. Being on the list does not show that any site actually blocked the owner.

Code: [`code/disposable-email/`](code/disposable-email/). Domain names are left out.
