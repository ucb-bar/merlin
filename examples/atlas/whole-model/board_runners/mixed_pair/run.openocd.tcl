# Generated offline for one pinned, model-qualified VMEM gate candidate.
# OpenOCD config and physical JTAG use are separate from preparation.
proc readhex {address} {
  set line [mdw $address 1]
  if {![regexp {:[[:space:]]*([0-9a-fA-F]+)} $line whole hex]} {
    error "could not parse mdw at $address: $line"
  }
  return [string tolower $hex]
}
proc checkhex {label actual expected} {
  if {$actual ne $expected} { error "$label mismatch: got $actual expected $expected" }
}

set case_name "mixed_pair"
set activation_words {5a46e6e2 d3dcd9d8 dbcedc59 62bcde65 52d6e6da 305ededa 4465e64c d43dda3b 6759dd61 49e05555 d5d352e6 6153e168 dbe0e0dc 5fd85b00 cf53ded3 e853e1d5 424ee455 47e4d564 ded452e2 6144e469 c5cce2e1 62cede53 5f5ae059 de42e4df d4cce8e3 2cba58c9 df415b5a 51d8cf6c 53c9dfe8 69e0d0ba 58e0da55 e23fd2ce df49e1d5 d6e8d455 dbe15060 40d95167 5a5a5ce3 6a58d14c e455d8d7 4551e0e3 5db0e4ba 58e3cdd4 ccdacfe1 5fcf345c df5dd2eb 68e04ddd c845d4c9 e4d928c3 bb3fdad9 dee3c95f d2d9d056 5bd8e662 c9e5cae0 4edcdbe8 d148e052 e2d8ecd3 dd4dea5b b0e5e052 5ddbcb5b 5ee1c360 e05cdfe3 655e405b dd61dc4d d0d2dcc9 61ccdad2 49d4d75a 58e149b6 65cbe065 e8e3dde2 60e4c956 52a8dcc9 e658ebba d5cfe3ca e1dcd7d2 4de2cfc2 5a50dc69 d8e1dcde 5d59e25d 5461df59 dd61ded4 5fdadcdb 57decf52 ced9c665 64d2df6b cee9e3e2 5adee6e0 d83ddf60 e448ea59 4a5cded4 57e1d9d6 d35d605e 49e1d469 dae4c1db 5959de5c dd56de5b cedfe452 ded1e4e0 cde3d4cd c8e0d651 5cdcde67 d5e2dfe7 6544e153 d638e45a dd56dcd3 d5dce3d2 52d5df64 dee2dfe1 5e5ade69 d6cbe2dc 64e1c9ca 5e40e1e0 e455e3e0 ccdfe84a e1dbcad4 bedfbbd7 62625a68 dfd5d9e9 5fdcd64b 4f55cbce e26150c9 61d1d43b 65d3d75e dfde5b4e 635fe16b e5dfdfe0 4fe4e3bb 5bcfde5d e3c7e5c8 db56e6dc c8e1df48 d6e4db4a 56dad165 dee4dae1 5d58dbd4 d94fdeb3 d5c5da41 5652e150 65e14f56 dfd842e1 615ddb6a dfd2e3e1 bae4b55b ba45d5bd e0cbe3cf cfd9e1d9 29e0d354 dcdbcc42 5ad1e263 dc4ce0db 63c45058 ca60dfdd e257d8d1 635ee5cc 60dfd65d e0d15fe0 64696169 41ddccd2 4ee2c4db e1bbdbdb d75fe5d8 e05bd1dc 5be4d85b e1e1595b 5859e268 5bd85c42 5cdee0dd e4d7e7c9 d2ccebd8 54d9e059 57e4d861 dbe95fd8 5bbc546b dd4e5ae1 6ae8d9e0 dad3dd33 d8d2e3d8 5f61e55a d2e04053 cf52c9e1 daccd464 dbebe2e8 5f5c60ce d1d8df5f e759e156 d4d4e2de 5ed9dfda dfbc5e8e 69604e6a c6e2d85b cde6e7d2 db63dfd8 3b50e854 6353e1db 5accdad9 4d5a62b6 5f5ddf69 d8e7e1cd 50e0e254 4649df59 e348eb5b c84bddce 55e0db60 e1e2dac3 395eda67 3653d9cd d1d2e253 6256dcdc d9c8e2e4 4addeaca 5bd3e34a 4dd459d1 634ec86a dcdce5df 62cfddc9 a05fde57 e2d3e361 5e5ae1bc ce434bd6 5a575dd6 68d9d363 5fe3e0e2 55e2c7cf 495ad74d e4d4e760 5a55dc5d 31e1d451 555a61cf 685be268 d4e6d9d0 5cdadd5a d658c03f e5cbe4c5 614ce5d6 60e5e03a d95258e1 63dc5262 e6d3dbe1 5ee2d4cc d454ddd3 dbdae7d2 5f60e45c 4be2e0d4 bad9b4c4 5d3fd768 c4e8d5d0 ae5ce452 d263dc5d d252e35c c5d6e1e2 dbd8ca5a 40e1db5d 5ed9e167 c9e2dcd3 5ad552e3 e25ad5c6 e23ee6d6}
set weight_words {dce5cd59 dadeddd7 e0dfc4ea e4e350dd 695f5fda 54484c63 61625ce0 6465546d 5e596160 d84cdfdd 59586062 d6e660d7 6064605f 626158e8 66555367 4156de5b 63ede8de 615ad763 e3e455e2 5a4063dd dbcb615c dde7dce0 66dad9e4 e8585e4c 60d5dad4 e2ddbfdf c05962eb e8d2ece1 59644dda d85de4df d8cf64e4 e162574a 5c60535a e8e961e2 e4ee5ce5 de623866 606254df 6965e7ec 4cca6dea dc65555f e3d8dbc0 375ddab1 64e64fb8 63485a63 dacbe066 61b8ccdf dfe05d60 bedae8e1 e2e268df 5b6556d6 dc4cecea 5b5b64e8 e35ae050 de665660 ba65d963 5e5fe95e e563e2e4 675d615b 61d169dc 60e45638 68ec65e2 5ad9c6d9 54d454ea 5d5f6860 5ce6ce4b e1dddce2 e241b84c 4ddcda52 dceb5ce9 54e264e7 e666d85a 585163e8 66534e5b e9595d5c 6a5e41b8 cddbccd8 cc59d862 5b5f58e4 e767e7ed db666461 db5b5cdb 5ce7e0c2 63535863 dc5a60d5 53dbe75f 5d5359e9 54b6d965 595d58c6 575669d8 61e4dde5 59685b49 67c6e3ec e7ead8ea d1df5f53 e547e661 4a5fd7e4 56ddbccc e65c5a53 6958594f 6ce45463 59d757dc eae5e167 666acd58 d4dce4e8 586e5fc0 e366e4df 53c4ef5c 6169e35e de595ade 675c6ad9 57dadde3 48dc58df e13e5867 615a41e2 51e55ad5 5b63e059 dee852c8 e76245e7 66635f5f e1e7dd56 d76e3666 e74be0e3 63d5ba59 4e5bdde6 4be266da c66168ec cd5b5f5e e06a426c 6452d165 d5e565e8 62625cdd 69ba635a 69ebdb61 dd616b56 666358e8 d5c85d69 e5e06ae1 dae3e166 67e15ad6 e4d960d9 e15b5957 66ed6039 5be25b33 be5660e5 ea59d2db b8da67d5 5f5bbaeb 4edd6667 cd526659 e251d957 4a4b4bd0 e4645138 65e06163 68cc6057 d4e24adc 6ade58ed 60d3eae3 eed9d1dd e167e5cf dce6e2ec c15a5756 51e86258 dee06254 6b4e4ae2 da66e747 c8e7daea b8d952e6 dade6e5a e65bd9e4 cedc49d9 4fe36de4 63c6e141 585ddae6 d0dee560 e5e15952 5beac24d 595ee45e e8543669 e05dd95b d164e5cd 535d67e1 e1d359e4 5668d35a 6bdad9e4 5964c9e2 2955e3e0 5956dc52 61d76de2 60626060 df5d58eb e96c5b5d e2d3e06d e548e065 e162d9e1 38e05c5a dfd95f5a b764dbe2 e7595e68 cf56d96b e267e866 57586758 c46d6056 6633dde7 61e05463 69e34edb e25ddd4e e0c038dc e1633b54 ccd9e344 d4e664e8 5c57dad6 5cd4dde5 5a5a534c 60d9e936 d8da43df 4c59e245 ec645567 54eae668 54bdda69 5ce8d85d 5a615558 eb52d0db 5c524ee8 44c9decc 65e25b52 dee4d2e8 4cd450e9 b468dce1 e55951dd e95d673e 65e4db6c e86555da e359c8e2 5c5756e8 dfdfe9d5 69da5b5b da4f5adc ddde665a 59e5e769 d9675a58 dcdce2e9 e0f0dad7 5864de67 e264c864 3fe25058 6ae767d8 e8eb6be9 59d958b2 52546159 d05fe0cb 475d615a 49dee4e1 ead76059 58dad5db cb61645f 64d760d9}
set expected_words {bd80bda3 bcc6bc02 3d0b3d00 bd86bc42 3d2c3de4 3c843d3c 3d843dfa bd623cf7 bdf6bde4 3d633d8c 3d403e19 bd34bde7 3d953dfe 3db9bda6 3da63d99 bc243d9c bdd7bd48 3cb23d26 3dbd3dd5 bd60bdd0 be003d35 bc38bd1c bc863e18 be363d22 bd8cbdb4 bd3e3d78 3dbc3ded 3e01be84 be1a3dbf bdbdbc68 3c313d0c be3cbdd3 bc5e3bf8 bd19bdd2 3ddc3e84 3d14be46 bd103e0c bd803c55 3d19bcf8 bdd1be25 bd7bbc91 3d803dfb 3c8c3e58 3c34bdf9 bd013e2a 3dacbd2e 3dbabcc8 bcfabcb4 bd16be34 3bd43c60 3e0d3da8 bd2bbdfe bd5d3e31 3de63cce 3c123e0e 3d3b3df9 bcb0bc80 bd95bdd1 3dfd3c22 bd5abdaf 3cd43d85 3c173cd0 3ce83d70 bccabd36 bdf2be37 bdad3e00 3e2dbc90 bd3bbd50 bd513dbe 3e32bd8c 3d523e5e bd813d94 bdc0bc4c bc3ebca2 3de53e0d bd2cbd0c bcbc3dcd bca9bc79 3c8b3e33 bcb83d85 bd8bbe71 be0d3d43 3e3a3cbc bcc5be14 bdeb3e1d 3dec3d68 bda93e3b bda23ddc bc6dbdf6 bdb8be17 3d75bdb2 3ccdbe13 bdd53db2 3ddb3c64 bd973dcd bda53d0e be04bd78 bd38bcc0 3de53d8a 3d48bdbe bdc03e2c 3dd23cd8 3b683d92 bdcbbce3 be41bd4d bcfc3e63 3e1b3def bd0cbd26 bd983d5c bdc2bd7f 3de23d86 be643b98 be253a60 bb903e1a 3d923e70 3caebdc3 bc923e31 bce6bd7d 3d1b3dfc bc943ca8 be0dbe74 bdea3e2e 3e06bb98 bda0bde6 be643d56 3da5bd16 bd153e13 be563e22 bdf4bd5e bd813c32 3df53dec 3d7dbd9e bd783e12 3c173ce0 3d63bc07 bb703d41 be65bde5 bd683db9 3da93d01 bd08bd50 be383d0e 3d4dbd9e bc6e3dc9 be583da7 bdfabc1c 3cbe3d81 3d2e3dab bd20bd70 3d263dca 3c32bd2a 3d4a3cce bdf4bd3c be25be17 bd993e25 3df03e23 3d92bdf1 bd1e3d90 3c413a08 3c5d3cd0 bd82bba2 bdabbe12 bd93bcda 3e2c3db8 3cb2be1c be0a3d31 3d0a3cf6 3bbcbc7e bdb23c40 bd3cbd58 bdae3e3c 3e513e90 3c9ebe7e bde73e1d bdb6bcdc bd303c04 be2cbc6a bd9cbdb1 3c90bd6e 3c123d8d 3ce9bdb0 3a603e33 3e173d20 3d8cbd88 3e2c3d9c be18bdbc be023e0a 3e36bab2 3d8dbd13 bdd53d99 3ceabbf0 be0b3e5a be293db0 bd9fbe3e bd0b3d19 3e04bd89 bc84bdcc bdc03c48 3e033b20 bd903e40 bd833ddc be04bd7e bc853de7 3d813dfc bdd0bd76 be1abd2c be0ebd48 3d323de6 be763d50 bda4bd67 bda13dfa 3e3c3c7e 3a20bd9e bd6f3d76 bd243c3c bd913dec bdc23dca bc69bd8d bd1c3c14 3da5bc88 3df7bde6 3bd83d7e 3dc4bd28 bcec3e88 3d8b3db6 bddabe34 bca6bccc 3df33caa 3c7ebe3a bcad3d90 3e0abd14 bca43e56 bc783dee bdc5bdd7 bce93e08 3dbfbc7c bc9cbd82 bda63e02 3e2bbd07 bd4e3dde be2dbc8b bd05bcf9 bd38bd8b 3d903da8 bc26bd90 bd013d9e 3d133c90 bd0c3dfc 3db43e17 bdb1be2b bd4c3cc5 3e433d9b bc0fbdc5 3d2f3e3e 3c313cc0 3d7c3dce 3a803d1c be913d3c 3dbabd72 3c9abc17 3d883d70 bd103cf6 3c8a3d16 3d89bd28 bdf9bd46 bde83e22 3df13cb0 3bc83ce2 be0dbd00 3d81bc54 bdca38c0 3c8a3e0a bdd6bc42 bd8cbd86 3d4d3c62 3df9bc97 be7a3da7 bd823cbf 3d6f3cc4 bbb43c28 bde3bd40 bc4cbdc0 be673d12 3e19bb70 be4abda0 bd643d55 bdf43c8f 3e08bdd4 be213e5c 3d74be2d be103cb8 3dfebd58 bd743d66 be083c34 3de93da2 bccbbe5c bddd3e89 3ce2bd39 3d45bb20 3e043e29 bc48bd2a bde0bd1e bdde3da8 3db73d98 bd9e3de7 bd50bdd8 3de8bd5c 3d9cbd50 bcce3df2 bd04bcc0 3e063d96 bca6bd20 bd6b3dd4 bd7fbd5e bcc8bc98 3dd6bc96 3c3a3c32 be283e19 3e193d88 3be0bded bd5f3d8e 3cb0bd40 3d9cbd34 3d51bd82 be0ebdaa 3bc83d74 bd283cb7 3da43d5a bd363cb6 bdc7bc83 bdca3d8a 3d38be13 be0abc40 3c663e1a bc443d2e 3d8f3d10 bdc4bcd8 be24bd41 3da4bdc0 3d83bd60 bcd6bd9b 3d063d33 3c543d3c 3d56bdb8 bdcd3daf be2b3c35 bda33b90 3dffbe2c bc30bd30 bd6e3d91 3d613bad bcb5be09 babc3da3 bd2cbdf5 bd753cc6 3e13bd88 be20bda4 bd463d8c bbe33db2 3e0ebd42 bdf33de9 3d7abe06 3c323c50 3c803bba be6e0000 bd04bd18 3d09bc3e 3d8dbd02 be353d9b bc8f3cff bdb93dbe 3d8e3d71 bddebca4 bcbe3ddb bdd83d2f 3df23dd6 be053dea bd78be10 3dc2bd8c 3dc03cfb be56bd22 bd293c64 bcecbd6e 3d8d3d6b bd16bd7c bd9fbda1 bd703c2b 3dbcbd21 bcdbbcea bd833cfe 3d873c72 3dabbdbd bda63ded bda03b62 3df93d40 3e073d54 be33bd28 bd193d0a 3a44bc03 3dc63d31 be063d1d bc95bd4e bcacbc44 3d0a3cdc bdf8bd07 bdbe3c82 3cdb3cdc 3d19bd1c bdad3db8 bdd43d83 3d913d4e 3d7f3d43 3d243d44 3baebd5e bd78bc40 3cbabc4a be2c3e0e bc8abe63 0000bc00 3e31bd56 bd5b3d77 bda2bcb7 3e2e3d8d 3cc6be2d bdf53e28 3e2fbe48 bd5bbb70 3e223dc1 be023bc0 be02bd26 bb433ca4 3c1ebdca bd943e30 be213e0d bd4a3cb6 bd25be29 bdb5bd4c 3d3d3df9 be02bd42 3d8e3e1a be083d96 be1d3d1d 3d843d80 3e163c71 3db0bcfb bc8bbc16 3d3e3d9c 3d28be31 bd903d6b be443d8e 0000bcc4 3dc9be1b bd14bdbf 3ce53d9f bde43d34 39a03cb6 bd943c8a bcabbe14 3d8e3c06 3ce0bca1 be4b3dba bda4bca4 3e23bc11 bc8ebd05 be0cbc86 be203ce5 bd0cbc6c 3de6bd1f 3d04bdb5 bd463def bd3c3bc8 3cbabd80 bde03c91 be363e71 3def3c96 3e02bc54 3dc2bd6c 3e113da6 bd4f3d7c 3d30bd44 bdcfbd24 bdf23e15 3d0e3c5e 3df2bc5e bdc5bd30 3d20bc24 3c903d52 bd89bc34 bca23da2 bd10bcb6 3e073bae 3e063d3a 3bcebd3c be07bd3c bc563d8d 3ceebc38 bd0b3db0 be8d3e05 3b183ba4 3cc2be15 3d7b3c24 3cf83dd8 3d463d04 bc11bcd4 bd59bd98 bd1ebd80 3d0bbcfa 3cdebd37 3d163cd4 3c38bbe8 3d5e3c52 3cfbbde4 bda63e39 bd80bda1 bcc6bc06 3d0c3cfc bd86bc34 3d2b3de6 3c893d3c 3d833dfa bd633cf7 bdf5bde4 3d643d8b 3d3e3e1a bd36bde6 3d953dfc 3dbabda5 3da73d99 bc1b3d9b bdd5bd47 3cb33d26 3dbd3dd9 bd62bdce be003d39 bc3cbd1b bc863e18 be363d24 bd8abdb4 bd403d79 3dbc3dee 3e00be84 be1a3dbd bdbdbc67 3c2c3d0d be3dbdcf bc653bfe bd19bdd2 3ddb3e85 3d16be47 bd123e0c bd843c53 3d1cbcf8 bdd2be26 bd7bbc8f 3d813dfb 3c8c3e57 3c34bdf8 bd023e2c 3dacbd30 3dbbbcca bcfbbcbc bd16be34 3bd53c62 3e0d3da5 bd2abdfc bd5b3e30 3de63ccc 3c133e0f 3d3a3dfb bcafbc7c bd96bdd2 3e003c19 bd58bdaf 3cd23d86 3c0e3cd1 3cec3d70 bcc6bd35 bdf4be38 bdad3e01 3e2cbc91 bd3dbd50 bd523dbb 3e30bd8c 3d543e5d bd813d92 bdc0bc4d bc38bca3 3de63e0e bd2ebd0e bcbd3dce bcabbc7b 3c8c3e32 bcb73d85 bd8abe71 be0b3d40 3e393cc0 bcc3be15 bde93e1d 3dee3d67 bda93e3c bda43ddc bc6dbdf7 bdb7be17 3d74bdb1 3cd0be13 bdd53db3 3dda3c61 bd983dcc bda63d0e be05bd78 bd3abcbe 3de83d8a 3d47bdbd bdbf3e2a 3dd23cd9 3b6f3d91 bdcbbce4 be40bd4f bcfa3e62 3e1b3df1 bd0dbd26 bd973d5c bdc1bd7f 3de33d86 be633b8e be253a84 bb833e1b 3d903e6e 3cafbdc3 bc923e33 bce4bd7d 3d1b3df8 bc963ca3 be0cbe73 bdeb3e30 3e07bba5 bda0bde8 be663d57 3da5bd15 bd1a3e14 be563e22 bdf3bd5d bd813c30 3df63dec 3d7dbd9f bd7b3e11 3c233ce1 3d63bc06 bb603d42 be64bde5 bd663dba 3daa3cfe bd08bd52 be393d0f 3d4dbd9f bc6f3dc8 be563da7 bdf9bc1a 3cbd3d81 3d2d3dac bd1fbd71 3d273dc9 3c38bd2b 3d493cce bdf5bd3d be24be17 bd9b3e28 3df03e22 3d95bdf4 bd1b3d91 3c4f3a10 3c5e3ccc bd81bbaa bdacbe13 bd93bcd9 3e2c3dbb 3caebe1d be093d32 3d0c3cf3 3bbfbc77 bdb13c3d bd3dbd59 bdae3e3e 3e543e90 3ca4be7d bde73e1c bdbabcdb bd283c07 be2cbc70 bd9fbdb1 3c90bd6e 3c0f3d8c 3cecbdb1 3ad03e32 3e183d21 3d8cbd88 3e2b3d9e be18bdbc be033e0a 3e35baa1 3d8cbd15 bdd63d99 3cecbbf3 be0c3e5a be283db0 bda1be3d bd0b3d18 3e05bd89 bc82bdcd bdc03c45 3e043b19 bd903e40 bd823ddb be05bd7e bc853de9 3d813df5 bdcfbd73 be1abd2d be0ebd49 3d313de6 be763d50 bda6bd65 bda13df8 3e3c3c80 b968bd9a bd6c3d77 bd283c41 bd8f3dec bdc63dc9 bc69bd8e bd1d3c11 3da3bc87 3df9bde4 3bd93d7a 3dc6bd27 bceb3e88 3d8a3db5 bddcbe35 bca6bccd 3df43cad 3c7abe39 bcae3d91 3e0cbd15 bca33e56 bc723def bdc5bdd8 bce63e09 3dbfbc74 bc9cbd81 bda73e03 3e2abd07 bd4e3ddf be2ebc90 bd07bcfe bd38bd8a 3d903da6 bc25bd8e bcfe3d9d 3d113c90 bd0d3dfd 3db43e17 bdb1be2a bd4d3cc7 3e453d99 bc07bdc8 3d313e3f 3c2b3cc0 3d793dcf 3a943d1f be903d3c 3dbabd6f 3c92bc17 3d893d71 bd153cf6 3c8f3d18 3d87bd27 bdf8bd4e bde63e24 3df03cae 3bc73ce2 be0cbcff 3d81bc5e bdc8b810 3c8f3e09 bdd7bc48 bd8cbd86 3d4d3c62 3df8bc91 be7a3da9 bd813cbf 3d703cc5 bb9d3c2c bde3bd3d bc5dbdc0 be653d0f 3e1bbb64 be4abda0 bd653d54 bdf53c92 3e08bdd7 be203e5d 3d71be2c be103cb7 3e00bd58 bd763d66 be0a3c39 3dee3da2 bcc9be5c bdde3e8b 3ce0bd39 3d46bb10 3e043e2a bc4cbd2a bde1bd1d bddf3da6 3db63d9b bd9e3de7 bd51bdd7 3de7bd5b 3d9bbd51 bccc3df3 bd08bcba 3e073d95 bca9bd21 bd6c3dd3 bd80bd5e bcc9bc99 3dd7bc95 3c3e3c38 be283e19 3e193d8a 3bddbdee bd613d91 3cacbd40 3d9cbd35 3d54bd83 be0fbdaa 3bdd3d70 bd2b3cba 3da43d5a bd383cb5 bdc8bc83 bdca3d8b 3d34be14 be09bc44 3c693e1b bc463d30 3d8f3d10 bdc4bce2 be23bd3f 3da5bdc0 3d82bd60 bcd8bd9a 3d013d30 3c523d3c 3d57bdb9 bdcd3daf be2b3c3b bda23b83 3e00be2c bc37bd32 bd693d90 3d5d3bad bcb3be09 bac23da5 bd2bbdf6 bd7a3ccb 3e14bd88 be21bda3 bd493d8c bbd83db3 3e0ebd45 bdf33dec 3d7bbe07 3c373c53 3c783bc4 be6fb9d2 bd04bd16 3d08bc38 3d8bbd03 be343d9c bc8c3d00 bdb83dc0 3d8f3d72 bdddbca1 bcb93ddc bdd93d2e 3df43dd6 be063deb bd76be10 3dc1bd8a 3dc13cfc be57bd22 bd293c68 bcedbd72 3d8e3d6b bd17bd7d bd9fbda0 bd713c26 3dbcbd21 bce1bce7 bd843cfb 3d8a3c73 3dabbdbf bda73dec bda33b4e 3dfa3d3c 3e073d55 be33bd28 bd193d09 3a47bc04 3dc53d31 be063d1d bc91bd4c bca7bc40 3d0a3cdf bdf7bd06 bdc43c82 3cdc3cda 3d17bd1d bdae3db9 bdd73d83 3d913d4d 3d7c3d41 3d233d43 3b98bd5e bd7abc3f 3cbbbc55 be2b3e0d bc84be62 ba98bbf6 3e34bd52 bd593d78 bd9ebcb8 3e2e3d8c 3cc5be2d bdf43e27 3e2fbe47 bd58bb62 3e243dc2 be023bb6 be03bd28 bb5a3ca3 3c1cbdca bd953e2f be223e0f bd4d3cb5 bd26be29 bdb7bd4e 3d3f3dfa be03bd40 3d8e3e1c be093d95 be1e3d1d 3d823d80 3e163c77 3db1bcf9 bc8cbc11 3d3e3d9c 3d27be32 bd8f3d6a be423d8b b9c0bcc5 3dcbbe1b bd14bdbf 3ce93d9f bde33d32 b90a3cb8 bd933c8c bcafbe15 3d8d3c04 3cdcbc9e be4c3dbb bda2bca7 3e24bc10 bc8ebd05 be0bbc8b be213ce7 bd0abc6c 3deabd1d 3d03bdb6 bd453df0 bd3c3bcb 3cbcbd7f bde13c9c be353e6f 3dee3c95 3e03bc5b 3dc2bd6c 3e103da6 bd4e3d80 3d30bd46 bdcfbd25 bdf33e16 3d0e3c5e 3df0bc62 bdc6bd2f 3d20bc1c 3c8f3d53 bd88bc31 bca33da2 bd12bcb4 3e073bb6 3e063d35 3bc4bd3b be09bd3d bc513d8d 3cebbc48 bd0c3db2 be8e3e05 3b253b9f 3cc2be15 3d7d3c27 3cf83dd9 3d453d05 bc12bcd7 bd5abd99 bd1ebd7f 3d09bcfe 3cddbd37 3d173ccd 3c36bbe1 3d603c56 3cfebde3 bda73e3b}
set image_words {c0002a73 c0102af3 40000393 00038007 04001067 00038407 04001067 50000393 00038207 04001067 00008077 04001067 02008077 04001067 3780025f 08001067 14000077 00101067 16010077 06001067 10000177 02001067 12000577 02001067 06204357 04001067 06214757 04001067 60000313 00032307 02001067 10030313 00032387 02001067 10030313 00032707 02001067 10030313 00032787 02001067 10030313 c0102b73 c0002bf3 414b8c33 415b0cb3 c10c1073 c11c9073 00000073}
set save_word_count 1538
set output_word_count 1024
set fixture_sha256 "e4f2e6c5900f3ebb8a4a050f58f924511da6068935eb251cc120345548c39b6f"
set image_sha256 "fed4444a213d56f8e632e9453b6d5940b34922299520c0fb974f7515c534e8a3"
set model_receipt_sha256 "ca0162dd0bb1d494437a7075935883e9e725e54c37708b87305798210dc54767"
set model_cycle_csr 906
set model_instret_csr 39
set host_may_be_halted 0
set atlas_may_be_running 0
set vm_saved 0
set im_saved 0
set vm_touched 0
set im_touched 0
set original_vm {}
set original_im {}
set result [catch {
  init
  set host_may_be_halted 1
  halt
  set misa_line [reg misa]
  if {![string match *0x800000000034112d* $misa_line]} {
    error "unexpected host MISA: $misa_line"
  }
  echo "HOST_MISA=$misa_line"
  mww 0x00040018 0
  checkhex EXEC_STOP [readhex 0x00040018] 00000000
  set prior_status [readhex 0x00040008]
  if {$prior_status ne "00000001" && $prior_status ne "00000005"} {
    error "unexpected prior Atlas halt status $prior_status"
  }
  echo "STATUS_BEFORE=$prior_status"
  mww 0x00040010 0
  mww 0x00040014 0
  mww 0x00040004 0
  checkhex DBG0_CLEARED [readhex 0x00040010] 00000000
  checkhex DBG1_CLEARED [readhex 0x00040014] 00000000
  checkhex INSTRET_CLEARED [readhex 0x00040004] 00000000

  # Save the complete fixture window and one word guard at each end.
  for {set i 0} {$i < $save_word_count} {incr i} {
    lappend original_vm [readhex [expr {0x20000ffc + 4*$i}]]
  }
  set vm_saved 1
  echo "VMEM_SAVED=$save_word_count WORDS"
  for {set i 0} {$i < [llength $image_words]} {incr i} {
    lappend original_im [readhex [expr {0x00020000 + 4*$i}]]
  }
  set im_saved 1
  echo "IMEM_SAVED=[llength $image_words] WORDS"

  set vm_touched 1
  for {set i 0} {$i < 256} {incr i} {
    mww [expr {0x20001000 + 4*$i}] 0x[lindex $activation_words $i]
    mww [expr {0x20001400 + 4*$i}] 0x[lindex $weight_words $i]
  }
  for {set i 0} {$i < $output_word_count} {incr i} {
    mww [expr {0x20001800 + 4*$i}] 0xa5a5a5a5
  }
  for {set i 0} {$i < 256} {incr i} {
    checkhex ACT_$i [readhex [expr {0x20001000 + 4*$i}]] [lindex $activation_words $i]
    checkhex WEIGHT_$i [readhex [expr {0x20001400 + 4*$i}]] [lindex $weight_words $i]
  }
  echo "OPERANDS_VERIFIED=512 WORDS"

  set im_touched 1
  for {set i 0} {$i < [llength $image_words]} {incr i} {
    set address [expr {0x00020000 + 4*$i}]
    mww $address 0x[lindex $image_words $i]
    checkhex IMEM_$i [readhex $address] [lindex $image_words $i]
  }
  echo "IMEM_VERIFIED=[llength $image_words] FIXTURE_SHA256=$fixture_sha256 IMAGE_SHA256=$image_sha256 MODEL_RECEIPT_SHA256=$model_receipt_sha256"

  set atlas_may_be_running 1
  mww 0x00040018 1
  set finished 0
  for {set attempt 0} {$attempt < 60} {incr attempt} {
    set status [readhex 0x00040008]
    if {$status eq "00000005"} { set finished 1; break }
    if {$status ne "00000000" && $status ne "00000001"} {
      error "unexpected Atlas status $status"
    }
  }
  if {!$finished} { error "$case_name did not ECALL within 60 bounded status reads" }
  checkhex STATUS_ECALL $status 00000005
  checkhex EXEC_AFTER_ECALL [readhex 0x00040018] 00000000
  scan [readhex 0x00040010] %x delta_cycles
  scan [readhex 0x00040014] %x delta_insts
  if {$delta_cycles < 1 || $delta_cycles > 10000000} { error "invalid cycle delta $delta_cycles" }
  if {$delta_insts < 1 || $delta_insts > 1000} { error "invalid instruction delta $delta_insts" }
  echo "ATLAS_CYCLES_SAMPLED=$delta_cycles MODEL_CYCLES_SAMPLED=$model_cycle_csr"
  echo "ATLAS_INSTRET_SAMPLED=$delta_insts MODEL_INSTRET_SAMPLED=$model_instret_csr"
  for {set i 0} {$i < $output_word_count} {incr i} {
    checkhex OUT_$i [readhex [expr {0x20001800 + 4*$i}]] [lindex $expected_words $i]
  }
  echo "OUTPUT_MATCHED=$output_word_count WORDS"
  checkhex GUARD_BEFORE [readhex 0x20000ffc] [lindex $original_vm 0]
  checkhex GUARD_AFTER [readhex [expr {0x20001800 + 4*$output_word_count}]] [lindex $original_vm [expr {$save_word_count - 1}]]
  echo "GUARDS_MATCHED=2 WORDS"
  mww 0x00040018 0
  checkhex EXEC_FINAL [readhex 0x00040018] 00000000
  set atlas_may_be_running 0
} failure]

set stop_rc 0
set stop_failure ""
if {$atlas_may_be_running} {
  set stop_rc [catch {
    mww 0x00040018 0
    checkhex EXEC_CLEANUP [readhex 0x00040018] 00000000
  } stop_failure]
  echo "ATLAS_STOP_CLEANUP_RC=$stop_rc $stop_failure"
}
set vm_restore_rc 0
set vm_restore_failure ""
if {$vm_touched && $vm_saved && !$stop_rc} {
  set vm_restore_rc [catch {
    for {set i 0} {$i < $save_word_count} {incr i} {
      mww [expr {0x20000ffc + 4*$i}] 0x[lindex $original_vm $i]
    }
    for {set i 0} {$i < $save_word_count} {incr i} {
      checkhex RESTORE_VM_$i [readhex [expr {0x20000ffc + 4*$i}]] [lindex $original_vm $i]
    }
    echo "VMEM_RESTORED=$save_word_count WORDS"
  } vm_restore_failure]
}
set im_restore_rc 0
set im_restore_failure ""
if {$im_touched && $im_saved && !$stop_rc} {
  set im_restore_rc [catch {
    for {set i 0} {$i < [llength $image_words]} {incr i} {
      mww [expr {0x00020000 + 4*$i}] 0x[lindex $original_im $i]
    }
    for {set i 0} {$i < [llength $image_words]} {incr i} {
      checkhex RESTORE_IM_$i [readhex [expr {0x00020000 + 4*$i}]] [lindex $original_im $i]
    }
    echo "IMEM_RESTORED=[llength $image_words] WORDS"
  } im_restore_failure]
}
set resume_rc 0
set resume_failure ""
if {$host_may_be_halted && !$stop_rc && !$vm_restore_rc && !$im_restore_rc} {
  set resume_rc [catch {resume} resume_failure]
  echo "HOST_RESUME_RC=$resume_rc $resume_failure"
} elseif {$host_may_be_halted} {
  echo "HOST_HELD_HALTED_FOR_RECOVERY=1"
}
if {$result || $stop_rc || $vm_restore_rc || $im_restore_rc || $resume_rc} {
  echo "RUN_RESULT=FAIL CASE=$case_name $failure $stop_failure $vm_restore_failure $im_restore_failure"
} else {
  echo "RUN_RESULT=PASS CASE=$case_name OUTPUT=$output_word_count VMEM=$save_word_count IMEM=[llength $image_words]"
}
shutdown
