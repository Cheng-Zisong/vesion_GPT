# CLARABEL production backend note

CLARABEL remains the production-default conic backend for joint communication+sensing beamforming.

The final implementation solves one numerically scaled base-QoS SOCP per joint candidate and independently rechecks the resulting physical SINRs, phase convention, and transmit power in original units. CPLEX/MOSEK can be used for cross-validation and CasADi/IPOPT remains a fallback.

The historical repeated QoS-margin bisection has been removed; see `CHANGELOG_BASE_QOS_FINAL.md` and `docs/QOS_OPERATING_POINT_ABLATION.md`.
