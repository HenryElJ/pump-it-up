select features.*, labels.status_group
from {{ ref('stg_train_features') }} as features
inner join {{ ref('stg_train_labels') }} as labels using (id)
