from yus.training_lineage_audit import Graph, api_key, public_node


def test_global_alias_connectors_do_not_imply_direct_training_links():
    global_graph=Graph()
    global_graph.add('train:a','api:left','api',{})
    global_graph.add('outside:x','api:left','api',{})
    global_graph.add('outside:x','api:right','api',{})
    global_graph.add('train:b','api:right','api',{})
    assert global_graph.find('train:a')==global_graph.find('train:b')
    local=Graph()
    for edge in global_graph.edges:
        if edge['a'].startswith('train:'):local.add(edge['a'],edge['b'],edge['kind'],{})
    assert local.find('train:a')!=local.find('train:b')


def test_legacy_name_normalization_is_not_real_api_identity_and_text_is_hashed():
    assert api_key('todo.add')==api_key('todo_add')
    assert public_node('description:private literal text').startswith('description:sha256:')
    assert 'private literal text' not in public_node('description:private literal text')
