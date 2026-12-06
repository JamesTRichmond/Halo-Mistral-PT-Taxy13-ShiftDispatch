# ShiftDispatch source packets

Each packet is immutable after acceptance. The manifest hashes the complete UTF-8 file. Any change requires a new hash and review.

`FEDERAL` packets preserve a narrow rule from the named issuing agency. They do not supply state, local, employer, manufacturer, scheduling, inventory, HR, or EHS authority. `EMPLOYER_POLICY` packets are fictional evaluation inputs and must say so in the packet and every derived case.

The federal packets quote the linked EPA guidance and cite the controlling CFR and rule effective date separately.
No scored scenario may cite a packet until its review is accepted. Employment policies are drafts with no effective
date. The manifest uses `acceptance: null` pending review. After James reviews a packet, record the reviewer, UTC
review time, reviewed packet SHA-256 and disposition in the manifest.
