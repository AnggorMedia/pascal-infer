\echo == BEFORE ==
select coalesce(key_alias,'(no alias)') as alias, coalesce(user_id,'-') as user_id,
       max_parallel_requests, rpm_limit, tpm_limit
from "LiteLLM_VerificationToken"
where key_alias is not null or user_id in ('alice','bob')
order by key_alias nulls last, user_id;

update "LiteLLM_VerificationToken"
set max_parallel_requests=6, updated_by='f3-fairness-20261225', updated_at=now()
where key_alias='svc-openwebui-family';

update "LiteLLM_VerificationToken"
set max_parallel_requests=3, updated_by='f3-fairness-20261225', updated_at=now()
where user_id in ('alice','bob') and team_id is null;

update "LiteLLM_VerificationToken"
set max_parallel_requests=4, updated_by='f3-fairness-20261225', updated_at=now()
where key_alias='mykey';

update "LiteLLM_VerificationToken"
set max_parallel_requests=3, rpm_limit=60, tpm_limit=200000,
    updated_by='f3-fairness-20261225', updated_at=now()
where key_alias like 'cp-%';

\echo == AFTER ==
select coalesce(key_alias,'(no alias)') as alias, coalesce(user_id,'-') as user_id,
       max_parallel_requests, rpm_limit, tpm_limit
from "LiteLLM_VerificationToken"
where key_alias is not null or user_id in ('alice','bob')
order by key_alias nulls last, user_id;
